"""LLM 클라이언트.

실제 실험은 vLLM의 OpenAI 호환 서버(scripts/serve_vllm.sh)에 HTTP로 요청한다.
파이프라인 코드를 GPU 없이 검증할 수 있도록 Mock 클라이언트도 둔다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class LLMResponse:
    texts: list[str]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reasons: list[str] = field(default_factory=list)


@dataclass
class UsageMeter:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    truncated: int = 0  # max_tokens에 걸려 잘린 응답 수 (finish_reason == "length")
    llm_time: float = 0.0  # LLM 응답을 기다린 시간의 합 (초)

    def add(self, r: LLMResponse, elapsed: float = 0.0):
        self.calls += 1
        self.llm_time += elapsed
        self.prompt_tokens += r.prompt_tokens
        self.completion_tokens += r.completion_tokens
        self.truncated += sum(1 for f in r.finish_reasons if f == "length")


# vLLM은 요청에 없는 샘플링 값을 모델 폴더의 generation_config.json에서 가져온다
# (Qwen2.5-Coder-7B는 repetition_penalty 1.1, top_p 0.8, top_k 20). temperature만 0으로 보내면
# penalty가 걸린 채 생성되고 모델마다 조건도 달라진다. 그래서 아래 값을 요청마다 명시한다.
FIXED_SAMPLING = {"repetition_penalty": 1.0, "top_k": -1}


class LLMClient:
    def chat(self, messages: list[dict], n: int = 1, temperature: float = 0.0,
             max_tokens: int = 1024, stop: list[str] | None = None, top_p: float = 1.0) -> LLMResponse:
        raise NotImplementedError


class OpenAICompatClient(LLMClient):
    def __init__(self, model: str, base_url: str = "http://localhost:8471/v1",
                 api_key: str = "EMPTY", timeout: float = 600.0, extra_body: dict | None = None):
        from openai import OpenAI

        self.model = model
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        self.extra_body = extra_body or {}

    def served_models(self) -> list[str]:
        """서버가 가지고 있는 모델 이름. 서버에 연결할 수 없으면 예외가 난다."""
        return [m.id for m in self.client.models.list().data]

    def chat(self, messages, n=1, temperature=0.0, max_tokens=1024, stop=None, top_p=1.0):
        r = self.client.chat.completions.create(
            model=self.model, messages=messages, n=n, temperature=temperature, top_p=top_p,
            max_tokens=max_tokens, stop=stop, extra_body={**FIXED_SAMPLING, **self.extra_body},
        )
        usage = r.usage
        return LLMResponse(
            texts=[c.message.content or "" for c in r.choices],
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            finish_reasons=[c.finish_reason or "" for c in r.choices],
        )


@dataclass
class MockClient(LLMClient):
    """GPU 없이 파이프라인을 점검하기 위한 가짜 클라이언트.

    responder(messages) -> str 를 주면 그 결과를 돌려준다.
    """
    responder: Callable[[list[dict]], str]
    log: list = field(default_factory=list)

    def chat(self, messages, n=1, temperature=0.0, max_tokens=1024, stop=None, top_p=1.0):
        self.log.append(messages)
        text = self.responder(messages)
        return LLMResponse(texts=[text] * n, prompt_tokens=sum(len(m["content"]) // 4 for m in messages))


_THINK_RE = re.compile(r"<think>.*?</think>", re.S)
_BLOCK_RE = re.compile(r"```(.*?)```", re.S)
_OPEN_BLOCK_RE = re.compile(r"```(.*)$", re.S)
# 코드 블록 첫 줄에 단어 하나만 있으면 언어 태그다 (```sql, ```sqlite, ```diff ...)
_TAG_LINE_RE = re.compile(r"[ \t]*([A-Za-z][\w+#.-]*)[ \t]*\r?\n")
# 줄바꿈 없이 붙여 쓴 경우 (```sql SELECT ...```)는 SQL 계열 태그만 인정한다
_TAG_INLINE_RE = re.compile(r"[ \t]*(sqlite3?|sql|mysql|postgresql|postgres|tsql|plsql)[ \t]+", re.I)
_SQL_TAGS = {"", "sql", "sqlite", "sqlite3", "mysql", "postgresql", "postgres", "tsql", "plsql", "duckdb"}
_LEAD_RE = re.compile(r"(?:\s+|--[^\n]*(?:\n|$)|/\*.*?\*/)*", re.S)  # 문장 앞의 공백과 주석
_SQL_START_RE = re.compile(r"(?:SELECT|WITH)\b", re.I)
# 줄 맨 앞에서 시작하는 SQL. WITH는 문장("With that in mind, ...")과 구분하려고 CTE 형태만 인정한다.
_LINE_START_RE = re.compile(
    r"^[ \t]*(?:SELECT\b|WITH\s+(?:RECURSIVE\s+)?[\w`\"\[\]]+\s*(?:\([^)]*\))?\s+AS\s*\()", re.I | re.M)
# 문장 중간에 섞인 SQL은 대문자 키워드일 때만 인정한다 ("please select ..." 같은 문장을 SQL로 오인하지 않도록).
_INLINE_RE = re.compile(r"\b(?:SELECT|WITH)\b")


def _split_block(block: str) -> tuple[str, str]:
    """코드 블록의 내용을 (언어 태그, 본문)으로 나눈다."""
    m = _TAG_LINE_RE.match(block)
    if m and m.group(1).lower() not in ("select", "with"):
        return m.group(1).lower(), block[m.end():]
    m = _TAG_INLINE_RE.match(block)
    if m:
        return m.group(1).lower(), block[m.end():]
    return "", block


def _starts_like_sql(body: str) -> bool:
    return bool(_SQL_START_RE.match(body, _LEAD_RE.match(body).end()))


def extract_sql_with_mode(text: str) -> tuple[str, str]:
    """모델 출력에서 SQL을 뽑고, 어떤 방식으로 뽑았는지도 돌려준다.

    mode: fence(정상) | fence_nosql(코드 블록은 있는데 SELECT/WITH로 시작하는 것이 없음)
          | open_fence(코드 블록이 닫히지 않음, 잘린 출력일 수 있음)
          | line(코드 블록 없이 줄 시작이 SQL) | inline(문장 중간) | raw(SQL을 못 찾음)
    fence가 아닌 경우가 많으면 프롬프트나 max_tokens를 점검해야 한다.

    코드 블록이 여러 개면 SQL로 시작하는 블록 중 마지막 것을 쓴다. 모델이 SQL 뒤에 예시 출력이나
    설명용 블록을 덧붙이는 경우가 있어서, 무조건 마지막 블록을 쓰면 안 된다.
    """
    text = _THINK_RE.sub("", text or "")
    blocks = [_split_block(b) for b in _BLOCK_RE.findall(text)]
    if blocks:
        good = [body for tag, body in blocks if tag in _SQL_TAGS and _starts_like_sql(body)]
        if good:
            sql, mode = good[-1], "fence"
        else:
            sqlish = [body for tag, body in blocks if tag in _SQL_TAGS]
            sql, mode = (sqlish[-1] if sqlish else blocks[-1][1]), "fence_nosql"
    elif (m := _OPEN_BLOCK_RE.search(text)):
        sql, mode = _split_block(m.group(1))[1], "open_fence"
    else:
        m = _LINE_START_RE.search(text)
        mode = "line"
        if not m:
            m = _INLINE_RE.search(text)
            mode = "inline"
        if m:
            sql = text[m.start():]
            # 뒤따르는 설명 문장을 잘라낸다: 세미콜론이 있으면 거기까지, 없으면 빈 줄 전까지
            sql = sql.split(";", 1)[0] if ";" in sql else re.split(r"\n\s*\n", sql, maxsplit=1)[0]
        else:
            sql, mode = text, "raw"
    # 공백은 건드리지 않는다. 문자열 리터럴 안의 연속 공백을 줄이면 값이 달라진다.
    return sql.strip().rstrip(";").strip(), mode


def extract_sql(text: str) -> str:
    """모델 출력에서 SQL만 뽑는다."""
    return extract_sql_with_mode(text)[0]


def make_client(cfg: dict) -> LLMClient:
    kind = cfg.get("kind", "openai")
    if kind == "openai":
        return OpenAICompatClient(
            model=cfg["model"], base_url=cfg.get("base_url", "http://localhost:8471/v1"),
            extra_body=cfg.get("extra_body"),
        )
    raise ValueError(f"unknown llm kind: {kind}")
