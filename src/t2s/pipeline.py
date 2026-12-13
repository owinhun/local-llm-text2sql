"""모듈을 config로 켜고 끄는 Text-to-SQL 파이프라인.

config 예시 (configs/exp/*.yaml 의 pipeline 항목):
    schema_style: names | ddl  # names: 테이블과 컬럼 이름만, ddl: CREATE TABLE 형태
    schema_linking: none | llm | oracle
    value_retrieval: false
    use_evidence: true
    with_samples: true
    with_desc: true
    repair_rounds: 0          # 실행 기반 수정 횟수
    fewshot_k: 0              # 1 이상이면 비슷한 train 문항을 예시로 넣는다 (modules/fewshot.py, 아직 구현하지 않음)
    n_candidates: 1           # 1이면 greedy, 2 이상이면 self-consistency
    temperature: 0.0          # n_candidates > 1 일 때의 샘플링 온도
    top_p: 1.0                # n_candidates > 1 일 때의 top-p
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import asdict, dataclass, field

from . import prompts
from .data import Example
from .llm import LLMClient, UsageMeter, extract_sql_with_mode
from .modules import fewshot
from .modules import schema_linking as sl
from .modules.value_index import load_index
from .schema import load_schema, render_schema, render_schema_names
from .sqlexec import execute_in_pool


@dataclass
class PipelineConfig:
    schema_style: str = "ddl"
    schema_linking: str = "none"
    value_retrieval: bool = False
    use_evidence: bool = True
    with_samples: bool = True
    with_desc: bool = True
    repair_rounds: int = 0
    fewshot_k: int = 0
    fewshot_pool: str = "train"
    n_candidates: int = 1
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 1024
    exec_timeout: float = 30.0
    value_index_dir: str | None = None


@dataclass
class Trace:
    question_id: int
    pred_sql: str = ""
    candidates: list = field(default_factory=list)
    linked: dict | None = None
    matched_values: list = field(default_factory=list)
    repairs: list = field(default_factory=list)
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    truncated: int = 0                 # max_tokens에 걸려 잘린 응답 수
    extract_modes: list = field(default_factory=list)  # 후보별 SQL 추출 방식 (fence가 정상)
    raw_outputs: list = field(default_factory=list)    # 생성 응답 원문 (추출기를 고쳐도 다시 생성하지 않도록)
    latency: float = 0.0               # 이 문항을 처리하는 데 걸린 전체 시간. 동시 처리 중의 대기를 포함한다
    llm_time: float = 0.0              # 그중 LLM 응답을 기다린 시간의 합
    error: str | None = None


def _result_key(rows) -> frozenset | None:
    try:
        return frozenset(rows)
    except TypeError:
        return None


class Pipeline:
    def __init__(self, client: LLMClient, cfg: PipelineConfig):
        self.client = client
        self.cfg = cfg

    # ---- 단계별 함수 -------------------------------------------------------
    def _link(self, ex: Example, schema, meter) -> dict | None:
        if self.cfg.schema_linking == "none":
            return None
        if self.cfg.schema_linking == "oracle":
            return sl.gold_schema_items(ex.gold_sql, schema) or None
        if self.cfg.schema_linking == "llm":
            return sl.llm_link(self.client, schema, ex.question, ex.evidence, self.cfg.use_evidence, meter)
        raise ValueError(self.cfg.schema_linking)

    def _values(self, ex: Example) -> list:
        if not self.cfg.value_retrieval:
            return []
        idx = load_index(self.cfg.value_index_dir, ex.db_id)
        if idx is None:
            return []
        text = ex.question + (" " + ex.evidence if self.cfg.use_evidence else "")
        return idx.search(text)

    def _chat(self, meter: UsageMeter, msgs: list[dict], **kw):
        t0 = time.time()
        r = self.client.chat(msgs, **kw)
        meter.add(r, time.time() - t0)
        return r

    def _repair(self, ex, schema_text, sql, meter, trace) -> str:
        """실행해 보고 오류나 빈 결과가 나오면 그 내용을 주고 다시 쓰게 한다.

        돌려주는 것은 시도한 SQL 중 실행 결과가 가장 나은 것이다 (결과 있음 > 빈 결과 > 오류. 같으면 나중 것).
        마지막에 받은 수정본도 실행해 본 뒤에 정하므로, 수정본이 오히려 망가졌으면 이전 것이 남는다.
        """
        if self.cfg.repair_rounds <= 0:
            return sql
        best, best_rank = sql, -1
        for rnd in range(self.cfg.repair_rounds + 1):
            res = execute_in_pool(ex.db_path, sql, timeout=self.cfg.exec_timeout, max_rows=50)
            rank = 2 if (res.ok and not res.empty) else (1 if res.ok else 0)
            if rank >= best_rank:
                best, best_rank = sql, rank
            if rank == 2 or rnd == self.cfg.repair_rounds:
                break
            feedback = (f"Execution error: {res.error}" if not res.ok
                        else "The query ran but returned an empty result. Check filter values, "
                             "joins and column choices.")
            msgs = prompts.repair_messages(schema_text, ex.question, ex.evidence, self.cfg.use_evidence,
                                           sql, feedback)
            r = self._chat(meter, msgs, temperature=0.0, max_tokens=self.cfg.max_tokens)
            new_sql, mode = extract_sql_with_mode(r.texts[0])
            trace.repairs.append({"feedback": feedback, "sql": new_sql, "mode": mode, "raw": r.texts[0]})
            if mode == "raw":  # 수정 응답에 SQL이 없다 ("고칠 것이 없다"는 문장 등). 더 묻지 않는다
                break
            sql = new_sql
        return best

    def _select(self, ex, candidates: list[str]) -> str:
        """실행 결과가 같은 후보끼리 묶어서 가장 큰 그룹을 고른다. 실패한 후보는 제외."""
        if len(set(candidates)) == 1:
            return candidates[0]
        keys: dict = {}
        for sql in dict.fromkeys(candidates):  # 같은 SQL은 한 번만 실행한다
            res = execute_in_pool(ex.db_path, sql, timeout=self.cfg.exec_timeout)
            keys[sql] = None if not res.ok else (_result_key(res.rows) if res.rows else ("__empty__",))
        groups: dict = {}
        order = []
        for sql in candidates:  # 같은 SQL이 여러 번 나왔으면 그만큼 표로 센다
            key = keys[sql]
            if key is None:
                continue
            groups.setdefault(key, []).append(sql)
            order.append(key)
        if not groups:
            return candidates[0]
        counts = Counter(order)
        # 빈 결과는 동률일 때 후순위
        best = max(groups, key=lambda k: (counts[k], k != ("__empty__",), -order.index(k)))
        return groups[best][0]

    # ---- 전체 실행 ---------------------------------------------------------
    def run(self, ex: Example) -> Trace:
        t0 = time.time()
        meter = UsageMeter()
        trace = Trace(question_id=ex.question_id)
        try:
            schema = load_schema(ex.db_path)
            keep = self._link(ex, schema, meter)
            trace.linked = {k: sorted(v) for k, v in keep.items()} if keep else None

            matches = self._values(ex)
            trace.matched_values = [list(m) for m in matches]
            extra = {}
            for tab, col, val, _ in matches:
                extra.setdefault((tab.lower(), col.lower()), []).append(val)
                if keep is not None:  # 값이 매칭된 컬럼은 linking 결과에 없더라도 포함
                    keep.setdefault(tab.lower(), set()).add(col.lower())

            if self.cfg.schema_style == "names":
                schema_text = render_schema_names(schema, keep=keep, extra_values=extra)
            elif self.cfg.schema_style == "ddl":
                schema_text = render_schema(schema, keep=keep, with_samples=self.cfg.with_samples,
                                            with_desc=self.cfg.with_desc, extra_values=extra)
            else:
                raise ValueError(f"unknown schema_style: {self.cfg.schema_style}")
            shots = (fewshot.select_examples(ex, fewshot.load_pool(self.cfg.fewshot_pool), self.cfg.fewshot_k)
                     if self.cfg.fewshot_k > 0 else None)
            msgs = prompts.generate_messages(schema_text, ex.question, ex.evidence, self.cfg.use_evidence, shots)
            n = self.cfg.n_candidates
            r = self._chat(meter, msgs, n=n, temperature=self.cfg.temperature if n > 1 else 0.0,
                           top_p=self.cfg.top_p if n > 1 else 1.0, max_tokens=self.cfg.max_tokens)
            trace.raw_outputs = list(r.texts)
            pairs = [extract_sql_with_mode(t) for t in r.texts]
            trace.extract_modes = [m for _, m in pairs]
            fixed: dict[str, str] = {}
            for c, _ in pairs:  # 같은 후보는 한 번만 실행하고 고친다
                if c not in fixed:
                    fixed[c] = self._repair(ex, schema_text, c, meter, trace)
            cands = [fixed[c] for c, _ in pairs]
            trace.candidates = cands
            trace.pred_sql = self._select(ex, cands)
        except Exception as e:  # noqa: BLE001 - 한 문항의 실패가 전체 실행을 멈추지 않게 한다
            trace.error = f"{type(e).__name__}: {e}"
        trace.llm_calls = meter.calls
        trace.prompt_tokens = meter.prompt_tokens
        trace.completion_tokens = meter.completion_tokens
        trace.truncated = meter.truncated
        trace.llm_time = meter.llm_time
        trace.latency = time.time() - t0
        return trace


def trace_to_dict(t: Trace) -> dict:
    return asdict(t)
