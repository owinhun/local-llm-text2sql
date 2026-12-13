"""GPU 없이 돌릴 수 있는 점검 테스트. BIRD 데이터가 필요한 테스트는 데이터가 없으면 건너뛴다."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from t2s import sqlexec  # noqa: E402
from t2s.data import load_paths, load_split, read_jsonl  # noqa: E402
from t2s.evaluation import evaluate, load_traces, paired_bootstrap, summarize  # noqa: E402
from t2s.llm import MockClient, extract_sql, extract_sql_with_mode  # noqa: E402
from t2s.modules import schema_linking as sl  # noqa: E402
from t2s.modules.value_index import ValueIndex, build_index  # noqa: E402
from t2s.pipeline import Pipeline, PipelineConfig  # noqa: E402
from t2s.schema import load_schema, render_schema, render_schema_names  # noqa: E402
from t2s.sqlexec import execute  # noqa: E402


def need_split(name: str) -> None:
    """configs/paths.yaml 에 그 split이 있고 파일이 받아져 있어야 한다. 없으면 테스트를 건너뛴다."""
    cfg = load_paths().get("splits", {}).get(name)
    if not cfg or not Path(cfg["questions"]).exists() or not Path(cfg["db_root"]).exists():
        pytest.skip(f"BIRD {name} 데이터가 없습니다 (configs/paths.yaml 참고)")


@pytest.fixture(scope="module")
def dev():
    need_split("dev")
    return load_split("dev")


@pytest.fixture(scope="module")
def sample(dev):
    # DB마다 몇 문항씩 골고루
    seen, out = {}, []
    for e in dev:
        if seen.get(e.db_id, 0) < 4:
            seen[e.db_id] = seen.get(e.db_id, 0) + 1
            out.append(e)
    return out


# ---- 기본 유틸 --------------------------------------------------------------
def test_extract_sql():
    assert extract_sql("```sql\nSELECT 1;\n```") == "SELECT 1"
    assert extract_sql("Here:\n```sql\nSELECT a\nFROM t\n```") == "SELECT a\nFROM t"
    assert extract_sql("<think>SELECT x</think>```sql SELECT 2```") == "SELECT 2"
    assert extract_sql("The answer is SELECT name FROM t;") == "SELECT name FROM t"


def test_extract_sql_does_not_start_inside_prose():
    """코드 블록이 없을 때 설명 문장을 SQL로 오인하지 않는다 (선행 연구 v1에서 보고된 결함)."""
    from t2s.llm import extract_sql_with_mode

    # 문장 속 소문자 with/select는 SQL 시작이 아니다
    out = "I will select the rows with the highest score.\nSELECT name FROM t ORDER BY score DESC LIMIT 1"
    assert extract_sql_with_mode(out) == ("SELECT name FROM t ORDER BY score DESC LIMIT 1", "line")
    # 줄 시작의 "With ..." 문장도 CTE가 아니면 SQL이 아니다
    out = "With that in mind, here is the query:\nSELECT a FROM t;\nThis returns a."
    assert extract_sql_with_mode(out) == ("SELECT a FROM t", "line")
    # CTE는 SQL 시작으로 인정
    out = "WITH x AS (SELECT 1 AS a)\nSELECT a FROM x"
    assert extract_sql_with_mode(out) == ("WITH x AS (SELECT 1 AS a)\nSELECT a FROM x", "line")
    # 여러 줄 SQL에서 하위 쿼리 줄을 시작으로 잡지 않는다
    out = "SELECT a FROM t WHERE b IN (\nSELECT b FROM u\n)"
    assert extract_sql_with_mode(out)[0].startswith("SELECT a FROM t")
    # 닫히지 않은 코드 블록(잘린 출력)은 표시가 남는다
    assert extract_sql_with_mode("```sql\nSELECT a FROM t WHERE") == ("SELECT a FROM t WHERE", "open_fence")
    assert extract_sql_with_mode("```sql\nSELECT 1\n```")[1] == "fence"
    assert extract_sql_with_mode("I cannot answer this.")[1] == "raw"


def test_extract_sql_from_messy_blocks():
    """실제 모델이 낼 법한 형태에서도 SQL만 뽑는다 (다른 언어 태그, SQL이 아닌 블록, 블록 여러 개)."""
    ex = extract_sql_with_mode
    assert ex("```sqlite\nSELECT a FROM t\n```") == ("SELECT a FROM t", "fence")
    assert ex("```mysql\nSELECT a FROM t\n```") == ("SELECT a FROM t", "fence")
    assert ex("```SQL\nSELECT a FROM t;\n```") == ("SELECT a FROM t", "fence")
    assert ex("```\nSELECT a FROM t\n```") == ("SELECT a FROM t", "fence")
    assert ex("```SELECT a FROM t```") == ("SELECT a FROM t", "fence")
    assert ex("```sql\n-- answer\nSELECT a FROM t\n```") == ("-- answer\nSELECT a FROM t", "fence")
    # SQL 뒤에 예시 출력이나 변경점 블록이 붙어도 SQL 블록을 고른다
    assert ex("```sql\nSELECT a FROM t\n```\nOutput:\n```\na\n---\n1\n```") == ("SELECT a FROM t", "fence")
    assert ex("```sql\nSELECT a FROM t\n```\n```diff\n- SELECT zzz\n+ SELECT a\n```") == ("SELECT a FROM t", "fence")
    # SQL 블록이 여러 개면 마지막 것 (처음 시도 뒤에 고친 답을 내는 경우)
    assert ex("```sql\nSELECT 1\n```\nCorrected:\n```sql\nSELECT 2\n```") == ("SELECT 2", "fence")
    # 코드 블록은 있는데 SQL이 없으면 표시가 남는다
    assert ex("```\na | b\n1 | 2\n```")[1] == "fence_nosql"
    # 문자열 안의 연속 공백을 줄이지 않는다
    assert ex("```sql\nSELECT a FROM t WHERE b = 'x  y'\n```")[0].endswith("'x  y'")
    assert ex("SELECT a FROM t WHERE b = 'x  y'")[0].endswith("'x  y'")


def test_minidev_loads():
    """개정판 Mini-Dev(jsonl)와 예전 판(json)이 모두 읽힌다 (설정해 둔 경우에만)."""
    need_split("minidev")
    need_split("minidev_2025")
    assert len(load_split("minidev")) == 500
    assert len(load_split("minidev_2025")) == 500


def test_readonly_and_timeout(tmp_path):
    """쓰기는 두 겹으로 막힌다: 조회가 아닌 문장은 실행하지 않고, 조회처럼 시작해도 DB가 읽기 전용이다.

    쓰기 문장을 시험하는 것이므로 실제 데이터가 아니라 임시 DB로 한다.
    """
    import sqlite3

    db = str(tmp_path / "t.sqlite")
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE t (a INTEGER)")
    conn.execute("INSERT INTO t VALUES (1), (2)")
    conn.commit()
    conn.close()

    for sql in ["DROP TABLE t", "DELETE FROM t", "PRAGMA journal_mode=WAL",
                f"ATTACH DATABASE '{tmp_path / 'new.sqlite'}' AS x", f"VACUUM INTO '{tmp_path / 'copy.sqlite'}'"]:
        r = execute(db, sql)
        assert not r.ok and "SELECT" in r.error, sql
    r = execute(db, "WITH x AS (SELECT 1) DELETE FROM t")
    assert not r.ok and "readonly" in r.error.lower()
    assert not (tmp_path / "new.sqlite").exists() and not (tmp_path / "copy.sqlite").exists()
    assert execute(db, "-- how many\n/* rows */ SELECT COUNT(*) FROM t").rows == [(2,)]

    r = execute(db, "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT count(*) FROM c",
                timeout=1.0)
    assert not r.ok and r.timeout and r.elapsed < 3.0


def test_sql_pool_matches_direct(sample):
    """별도 프로세스에서 실행해도 결과가 같고, 끝나지 않는 쿼리가 있어도 다른 쿼리는 제때 끝난다."""
    from concurrent.futures import ThreadPoolExecutor

    e = sample[0]
    inf = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT count(*) FROM c"
    sqlexec.start_pool(4)
    try:
        with ThreadPoolExecutor(8) as tp:
            bad = [tp.submit(sqlexec.execute_in_pool, e.db_path, inf, 5.0) for _ in range(2)]
            got = list(tp.map(lambda x: sqlexec.execute_in_pool(x.db_path, x.gold_sql, 30.0, 50), sample[:12]))
            assert all(f.result().timeout for f in bad)
        want = [execute(x.db_path, x.gold_sql, 30.0, 50) for x in sample[:12]]
        assert [(r.ok, r.rows) for r in got] == [(r.ok, r.rows) for r in want]
        assert max(r.elapsed for r in got) < 5.0
    finally:
        sqlexec.stop_pool()


def test_dev_size(dev):
    assert len(dev) == 1534


# ---- 스키마 -----------------------------------------------------------------
def test_schema_render_all_dbs(dev):
    for db_path in sorted({e.db_path for e in dev}):
        s = load_schema(db_path)
        text = render_schema(s)
        assert "CREATE TABLE" in text and len(s.tables) > 0


def test_names_only_schema(dev):
    """가장 단순한 표현: 이름만 있고 타입, 설명, 예시값이 없어야 한다."""
    s = load_schema(dev[0].db_path)
    text = render_schema_names(s)
    assert "CREATE TABLE" not in text and "--" not in text and "INTEGER" not in text
    assert all(t.name in text for t in s.tables)
    assert len(text) < len(render_schema(s)) / 3
    with_vals = render_schema_names(s, extra_values={("frpm", "county name"): ["Alameda"]})
    assert "Matched values:" in with_vals and "'Alameda'" in with_vals


def test_schema_render_details(dev):
    """예약어 이름은 인용하고, 쉼표는 주석 앞에 둔다."""
    import re

    e = next(x for x in dev if x.db_id == "financial")
    s = load_schema(e.db_path)
    rich, plain = render_schema(s), render_schema(s, with_samples=False, with_desc=False)
    assert "CREATE TABLE `order` (" in rich and "`order`(" in render_schema_names(s)
    # 설명과 예시값을 지우면 타입만 있는 표현과 같아야 한다. 결과표의 2번 줄과 3번 줄이 주석만 다르다는 뜻이고,
    # 쉼표가 주석 뒤가 아니라 앞에 있다는 뜻이기도 하다.
    assert re.sub(r"  -- [^\n]*", "", rich) == plain


def test_traindev_split():
    """동작 확인용 셋: 200문항이고 dev와 DB가 겹치지 않으며 정답 SQL이 실행된다."""
    need_split("traindev")
    need_split("dev")
    td = load_split("traindev")
    dev_dbs = {e.db_id for e in load_split("dev")}
    assert len(td) == 200 and not ({e.db_id for e in td} & dev_dbs)
    r = execute(td[0].db_path, td[0].gold_sql)
    assert r.ok and r.rows


def test_oracle_linking_recall(sample):
    rec = []
    for e in sample:
        s = load_schema(e.db_path)
        gold = sl.gold_schema_items(e.gold_sql, s)
        assert gold, e.gold_sql
        rec.append(sl.linking_scores(gold, gold)["column_recall"])
    assert min(rec) == 1.0


# ---- 평가기 -----------------------------------------------------------------
def test_gold_as_prediction_is_100(sample):
    preds = {e.question_id: e.gold_sql for e in sample}
    res = evaluate(sample, preds, workers=4)
    assert all(r["correct"] == 1 for r in res if r["gold_ok"])
    summ = summarize(res)
    assert summ["overall"]["ex"] > 0.99


def test_wrong_prediction_is_0(sample):
    preds = {e.question_id: "SELECT 1 WHERE 0" for e in sample}
    res = evaluate(sample, preds, workers=4)
    assert sum(r["correct"] for r in res) == 0


def test_paired_bootstrap():
    r = paired_bootstrap([0] * 50 + [1] * 50, [1] * 100)
    assert r["delta"] == pytest.approx(0.5) and r["p_better"] == 1.0


# ---- 파이프라인 (Mock LLM) ---------------------------------------------------
def _gold_responder(examples):
    by_q = {e.question: e for e in examples}

    def respond(messages):
        user = messages[-1]["content"]
        for q, e in by_q.items():
            if q in user:
                if "List the tables and columns" in user:
                    s = load_schema(e.db_path)
                    g = sl.gold_schema_items(e.gold_sql, s)
                    return json.dumps({k: sorted(v) for k, v in g.items()})
                return f"```sql\n{e.gold_sql}\n```"
        return "```sql\nSELECT 1\n```"
    return respond


def test_pipeline_with_oracle_mock(sample):
    client = MockClient(_gold_responder(sample))
    pipe = Pipeline(client, PipelineConfig(schema_linking="llm", repair_rounds=1))
    traces = [pipe.run(e) for e in sample]
    assert not [t.error for t in traces if t.error]
    res = evaluate(sample, {t.question_id: t.pred_sql for t in traces}, workers=4)
    assert summarize(res)["overall"]["ex"] > 0.99


def test_pipeline_names_style(sample):
    client = MockClient(_gold_responder(sample))
    pipe = Pipeline(client, PipelineConfig(schema_style="names"))
    t = pipe.run(sample[0])
    assert not t.error and t.pred_sql == sample[0].gold_sql
    assert "CREATE TABLE" not in client.log[-1][-1]["content"]


def test_repair_fixes_broken_sql(sample):
    e = sample[0]
    calls = {"n": 0}

    def respond(messages):
        calls["n"] += 1
        if calls["n"] == 1:
            return "```sql\nSELECT no_such_col FROM frpm\n```"
        assert "Execution error" in messages[-1]["content"]
        return f"```sql\n{e.gold_sql}\n```"

    pipe = Pipeline(MockClient(respond), PipelineConfig(repair_rounds=2))
    t = pipe.run(e)
    assert t.pred_sql == e.gold_sql and len(t.repairs) == 1
    assert t.extract_modes == ["fence"] and t.truncated == 0


def test_repair_keeps_working_sql(sample):
    """수정 응답에 SQL이 없거나 수정본이 더 나빠지면 이전 SQL을 유지한다."""
    e = sample[0]
    empty = "SELECT * FROM frpm WHERE 1 = 0"

    # (1) 빈 결과 → 모델이 문장으로만 답함 → 처음 SQL 유지, 더 묻지 않음
    pipe = Pipeline(MockClient(lambda m: f"```sql\n{empty}\n```" if "Previous SQL" not in m[-1]["content"]
                               else "I believe the query is already correct."), PipelineConfig(repair_rounds=2))
    t = pipe.run(e)
    assert t.pred_sql == empty and len(t.repairs) == 1 and t.repairs[0]["mode"] == "raw" and t.llm_calls == 2

    # (2) 빈 결과 → 수정본이 실행 오류 → 실행은 되던 처음 SQL 유지
    pipe = Pipeline(MockClient(lambda m: f"```sql\n{empty}\n```" if "Previous SQL" not in m[-1]["content"]
                               else "```sql\nSELECT no_such_col FROM frpm\n```"), PipelineConfig(repair_rounds=1))
    t = pipe.run(e)
    assert t.pred_sql == empty and t.raw_outputs and not t.error


def test_truncation_is_recorded(sample):
    """max_tokens에 걸려 잘린 응답은 trace에 남아야 한다 (조용히 틀린 답으로 집계되지 않도록)."""
    from t2s.llm import LLMResponse

    class Cut(MockClient):
        def chat(self, messages, n=1, **kw):
            return LLMResponse(texts=["```sql\nSELECT * FROM frpm WHERE"], finish_reasons=["length"])

    t = Pipeline(Cut(lambda m: ""), PipelineConfig()).run(sample[0])
    assert t.truncated == 1 and t.extract_modes == ["open_fence"]


def test_self_consistency_majority(sample):
    e = sample[0]
    outs = iter([e.gold_sql, "SELECT 1", e.gold_sql])

    class Multi(MockClient):
        def chat(self, messages, n=1, **kw):
            from t2s.llm import LLMResponse
            return LLMResponse(texts=[f"```sql\n{next(outs)}\n```" for _ in range(n)])

    pipe = Pipeline(Multi(lambda m: ""), PipelineConfig(n_candidates=3, temperature=0.8))
    assert pipe.run(e).pred_sql == e.gold_sql


def test_value_index_small(dev):
    e = next(x for x in dev if x.db_id == "california_schools")
    idx = build_index(e.db_path)
    hits = idx.search("schools in Alameda county")
    assert any(v == "Alameda" for _, _, v, _ in hits)


def test_value_search_is_deterministic():
    """점수가 같은 값들의 순서가 넣은 순서나 실행 환경에 따라 달라지지 않는다."""
    vals = [("t", "c", "Alameda"), ("u", "c", "Alameda"), ("a", "z", "Alameda"), ("t", "b", "Alameda")]
    outs = []
    for order in (vals, vals[::-1]):
        idx = ValueIndex("x", list(order), {"alameda": list(range(len(order)))})
        outs.append(idx.search("schools in Alameda", top_k=2))
    assert outs[0] == outs[1] == [("a", "z", "Alameda", 100.0), ("t", "b", "Alameda", 100.0)]
    # 한 값이 여러 컬럼에 있어도 다른 값이 밀려나지 않는다
    vals = [("a", "c1", "Alameda"), ("a", "c2", "Alameda"), ("a", "c3", "Alameda"), ("z", "c", "Fresno")]
    idx = ValueIndex("x", vals, {"alameda": [0, 1, 2], "fresno": [3]})
    assert [(t, v) for t, _, v, _ in idx.search("Alameda and Fresno", top_k=2)] == [("a", "Alameda"), ("z", "Fresno")]


def test_result_file_reading(tmp_path):
    """오류 뒤 재시도로 줄이 여러 개인 문항은 정상 줄 하나만 쓰고, 잘린 마지막 줄은 건너뛴다."""
    p = tmp_path / "r.jsonl"
    rows = [{"question_id": 1, "error": "x", "pred_sql": ""}, {"question_id": 2, "pred_sql": "SELECT 2"},
            {"question_id": 1, "pred_sql": "SELECT 1", "error": None}, {"question_id": 3, "error": "y", "pred_sql": ""}]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n" + '{"question_id": 4, "pred_')
    assert len(read_jsonl(p)) == 4
    by_q = load_traces(p)
    assert by_q[1]["pred_sql"] == "SELECT 1" and by_q[3]["error"] == "y" and set(by_q) == {1, 2, 3}


# ---- few-shot 예시 (연결만 확인한다. 고르는 방법은 아직 구현하지 않았다) ----------------
def test_fewshot_examples_reach_the_prompt(sample, monkeypatch):
    from t2s.modules import fewshot

    pool = tuple(sample[1:4])
    picked = []

    def fake_select(ex, got_pool, k):
        picked.append((ex.question_id, got_pool, k))
        return [fewshot.as_shot(e) for e in got_pool[:k]]

    monkeypatch.setattr(fewshot, "load_pool", lambda split="train": pool)
    monkeypatch.setattr(fewshot, "select_examples", fake_select)
    client = MockClient(_gold_responder(sample))
    t = Pipeline(client, PipelineConfig(fewshot_k=2)).run(sample[0])
    assert not t.error and t.pred_sql == sample[0].gold_sql and picked == [(sample[0].question_id, pool, 2)]
    msgs = client.log[-1]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert sample[1].question in msgs[1]["content"] and sample[1].gold_sql in msgs[2]["content"]
    assert sample[0].question in msgs[-1]["content"]


def test_fewshot_is_off_by_default_and_unfinished_part_says_so(sample):
    from t2s.modules import fewshot

    client = MockClient(_gold_responder(sample))
    Pipeline(client, PipelineConfig()).run(sample[0])
    assert [m["role"] for m in client.log[-1]] == ["system", "user"]            # 기본 설정에서는 예시가 들어가지 않는다
    try:
        fewshot.select_examples(sample[0], tuple(sample), 3)
    except NotImplementedError:
        return   # 아직 만들지 않은 상태. 만들고 나면 아래 조건을 지켜야 한다
    shots = fewshot.select_examples(sample[0], tuple(sample), 3)
    assert len(shots) <= 3 and all(set(s) >= {"user", "sql"} for s in shots)
    assert all(sample[0].question not in s["user"] for s in shots)              # 자기 자신을 예시로 고르지 않는다


def test_corrupted_output_detection():
    """서빙 문제로 깨진 응답(처음 실행에서 본 모양)은 잡고, 정상 응답(틀린 SQL 포함)은 잡지 않는다."""
    from t2s.evaluation import corrupted_outputs, looks_corrupted
    broken = ["```sql\n", "```sql\n```", "```\n", "```sqlEGIN", "```sqlsql\nSELECT 1\n```",
              "```sql\nSELECTSELECT\n```", "SELECT a\nFROM FROM t", "SELECT * FROM t WHERE WHERE a = 1", ""]
    normal = ["```sql\nSELECT a FROM b;\n```", "```sqlite\nSELECT 1\n```", "SELECT a FROM t ORDER BY x",
              "```sql\nSELECT nonexistent_col FROM wrong_table GROUP BY 1\n```"]
    assert all(looks_corrupted(t) for t in broken)
    assert not any(looks_corrupted(t) for t in normal)
    trace = {"raw_outputs": ["```sql\nSELECT 1\n```"], "repairs": [{"raw": "```sql\n"}, {"raw": None}]}
    assert corrupted_outputs(trace) == 1
