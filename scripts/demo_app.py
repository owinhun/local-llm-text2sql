"""데모: 질문을 넣으면 SQL과 실행 결과를 보여주는 웹 화면.

    bash scripts/serve_vllm.sh coder7b            # 터미널 1: 모델 서버
    python scripts/demo_app.py --model coder7b    # 터미널 2: 데모 (기본 포트 8472)

서버 밖의 내 컴퓨터에서 보려면 SSH 포트 전달을 쓴다.
    ssh -L 8472:localhost:8472 <서버 주소>     → 브라우저에서 http://localhost:8472

DB와 질문을 고르면 파이프라인(스키마 표현 → DB 값 검색 → SQL 생성 → 실행 기반 수정)을 한 번 돌리고
최종 SQL, 실행 결과, 중간 과정을 보여준다. 화면은 서버에서 HTML로 만들어 보낸다 (자바스크립트 없음).

모델 서버 없이 보려면 저장된 실행 기록을 다시 보여주는 방식으로 띄운다 (GPU 불필요).
    python scripts/demo_app.py --replay                 # results/<모델>/<split>/ 의 기록
이때는 모델을 새로 돌리지 않는다. 데이터셋에 있는 질문(예시 질문)만 고를 수 있고, 그 질문을 예전에 처리한 기록의 SQL을
지금 DB에서 다시 실행해 보여준다. 저장된 채점 결과와 정답 SQL도 같이 보여준다. 화면에도 그렇게 적힌다.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode

import uvicorn
import yaml
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from jinja2 import Environment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from t2s.data import PROJECT_ROOT, Example, load_paths, load_split, read_jsonl  # noqa: E402
from t2s.llm import extract_sql_with_mode, make_client  # noqa: E402
from t2s.pipeline import Pipeline, PipelineConfig, trace_to_dict  # noqa: E402
from t2s.sqlexec import execute  # noqa: E402

LABELS = {
    "r1_names": "1. 테이블과 컬럼 이름만",
    "r2_ddl": "2. + 타입과 키",
    "r3_rich": "3. + 컬럼 설명과 예시값",
    "r4_value": "4. + DB 값 검색",
    "r5_repair": "5. + 실행 기반 수정 (최종 설정)",
    "r6_no_evidence": "6. 최종 설정, 힌트를 쓰지 않음",
}
MAX_ROWS = 50
MAX_EXAMPLES = 6           # 예시 질문 수 (저장된 기록을 보여줄 때는 더 많이 보여준다)
MAX_EXAMPLES_REPLAY = 30

PAGE = Environment(autoescape=True).from_string("""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Text-to-SQL 데모</title>
<style>
  body { font-family: system-ui, -apple-system, "Segoe UI", "Noto Sans KR", sans-serif; margin: 0;
         background: #f6f7f9; color: #1c2330; }
  main { max-width: 1000px; margin: 0 auto; padding: 24px 20px 60px; }
  h1 { font-size: 22px; margin: 0 0 4px; }
  h2 { font-size: 16px; margin: 0 0 10px; }
  .sub { color: #5b6677; margin: 0 0 18px; font-size: 14px; }
  .card { background: #fff; border: 1px solid #dfe3ea; border-radius: 10px; padding: 16px 18px; margin: 14px 0; }
  .dbs a { display: inline-block; margin: 0 6px 6px 0; padding: 4px 10px; border: 1px solid #cfd6e0;
           border-radius: 14px; font-size: 13px; color: #2b3a55; text-decoration: none; background: #fff; }
  .dbs a.on { background: #1f4fd8; border-color: #1f4fd8; color: #fff; }
  label { display: block; font-size: 13px; color: #5b6677; margin: 10px 0 4px; }
  textarea, select { width: 100%; box-sizing: border-box; font: inherit; padding: 8px 10px;
                     border: 1px solid #cfd6e0; border-radius: 8px; background: #fff; }
  button { margin-top: 12px; font: inherit; font-weight: 600; padding: 9px 22px; border: 0;
           border-radius: 8px; background: #1f4fd8; color: #fff; cursor: pointer; }
  pre { background: #0f172a; color: #e2e8f0; padding: 12px 14px; border-radius: 8px; overflow-x: auto;
        font-size: 13px; line-height: 1.5; margin: 8px 0; white-space: pre-wrap; word-break: break-word; }
  table { border-collapse: collapse; font-size: 13px; width: 100%; }
  th, td { border: 1px solid #dfe3ea; padding: 5px 9px; text-align: left; }
  th { background: #eef1f6; }
  .scroll { overflow-x: auto; }
  .step { border-left: 3px solid #cfd6e0; padding: 2px 0 2px 12px; margin: 12px 0; }
  .step h3 { font-size: 14px; margin: 0 0 4px; }
  .muted { color: #5b6677; font-size: 13px; }
  .err { color: #b42318; }
  .examples a { display: block; font-size: 13px; color: #1f4fd8; text-decoration: none; margin: 5px 0; }
  .stats span { display: inline-block; margin-right: 16px; font-size: 13px; color: #5b6677; }
  .banner { background: #fff7e0; border: 1px solid #e0a800; border-radius: 8px; padding: 8px 12px; font-size: 13px; margin: 0 0 14px; }
  .ok { color: #1a7f37; }
  .tag { font-size: 12px; margin-left: 6px; }
  code { background: #eef1f6; padding: 1px 5px; border-radius: 4px; font-size: 12.5px; }
  details { margin: 8px 0; }
  summary { cursor: pointer; font-size: 13px; color: #2b3a55; }
</style>
</head>
<body>
<main>
  <h1>Text-to-SQL 데모</h1>
  <p class="sub">질문을 SQL로 바꿔 실행합니다. 모델: {{ model }} (로컬 서버) · 데이터: BIRD {{ split }}</p>
  {% if replay %}<p class="banner">저장된 실행 기록을 다시 보여주는 화면입니다. 모델을 지금 돌리는 것이 아니라, 예전에 만든 SQL을 지금 DB에서 다시 실행합니다. 기록: <code>{{ replay.dir }}</code> ({{ replay.detail }})</p>{% endif %}

  <div class="card">
    <h2>1. 데이터베이스</h2>
    <div class="dbs">
      {% for d in dbs %}<a href="{{ link(d, '', '', config) }}" class="{{ 'on' if d == db else '' }}">{{ d }}</a>{% endfor %}
    </div>
    <h2 style="margin-top:14px">2. 질문</h2>
    <form method="get" action="/ask">
      <input type="hidden" name="db" value="{{ db }}">
      <label for="q">질문 (영어)</label>
      <textarea id="q" name="q" rows="2" required>{{ q }}</textarea>
      <label for="hint">힌트 (선택. 용어의 뜻이나 계산 방법을 알려준다)</label>
      <textarea id="hint" name="hint" rows="2">{{ hint }}</textarea>
      <label for="config">설정</label>
      <select id="config" name="config">
        {% for key, label in labels.items() %}<option value="{{ key }}" {{ 'selected' if key == config else '' }}>{{ label }}</option>{% endfor %}
      </select>
      <button type="submit">{{ '저장된 결과 보기' if replay else 'SQL 만들고 실행' }}</button>
    </form>
    {% if notice %}<p class="err">{{ notice }}</p>{% endif %}
    <div class="examples">
      <label>{{ '데이터셋의 질문 (누르면 위 칸에 채워집니다. 저장된 기록은 이 질문들에만 있습니다)' if replay else '예시 질문 (누르면 위 칸에 채워집니다)' }}</label>
      {% for e in examples %}<a href="{{ link(db, e.question, e.evidence, config) }}">{{ e.question }}{% if e.mark is not none %}<span class="tag {{ 'ok' if e.mark else 'err' }}">{{ '맞음' if e.mark else '틀림' }}</span>{% endif %}</a>{% endfor %}
    </div>
  </div>

  {% if r %}
  <div class="card">
    <h2>결과</h2>
    {% if r.error %}<p class="err">처리 중 오류: {{ r.error }}</p>{% endif %}
    {% if r.sql %}
      <pre>{{ r.sql }}</pre>
      {% if not r.ok %}
        <p class="err">실행 실패: {{ r.exec_error }}</p>
      {% elif not r.rows %}
        <p class="muted">실행 결과가 비어 있습니다 (0행).</p>
      {% else %}
        <div class="scroll"><table>
          <tr>{% for c in r.columns %}<th>{{ c }}</th>{% endfor %}</tr>
          {% for row in r.rows %}<tr>{% for v in row %}<td>{{ v }}</td>{% endfor %}</tr>{% endfor %}
        </table></div>
        <p class="muted">{{ r.rows|length }}행{{ ' (처음 ' ~ max_rows ~ '행만 표시)' if r.more else '' }}</p>
      {% endif %}
    {% endif %}
    <div class="stats">
      <span>걸린 시간 {{ '%.1f'|format(r.latency) }}초{{ ' (여러 문항을 동시에 돌린 기록이라 대기 시간이 섞여 있음)' if replay else '' }}</span>
      <span>LLM 호출 {{ r.llm_calls }}회</span>
      <span>토큰 입력 {{ r.prompt_tokens }} / 출력 {{ r.completion_tokens }}</span>
    </div>
    {% if r.mark is not none %}
    <p class="{{ 'ok' if r.mark else 'err' }}" style="margin-bottom:0">저장된 채점 결과: 실행 결과가 정답과 {{ '같음' if r.mark else '다름' }}</p>
    {% endif %}
    {% if r.gold_sql %}
    <details>
      <summary>정답 SQL 보기</summary>
      <pre>{{ r.gold_sql }}</pre>
    </details>
    {% endif %}
  </div>

  <div class="card">
    <h2>처리 과정</h2>
    <div class="step">
      <h3>DB 값 검색</h3>
      {% if r.matched %}
        <p class="muted">질문 속 표현과 일치하는 실제 DB 값을 찾아 프롬프트에 넣었습니다.</p>
        <pre>{% for v in r.matched %}{{ v[0] }}.{{ v[1] }} = '{{ v[2] }}'
{% endfor %}</pre>
      {% else %}<p class="muted">{{ '이 설정은 값 검색을 쓰지 않습니다.' if not r.value_retrieval else '일치하는 값이 없었습니다.' }}</p>{% endif %}
    </div>
    <div class="step">
      <h3>SQL 생성</h3>
      <pre>{{ r.first_sql }}</pre>
    </div>
    <div class="step">
      <h3>실행 기반 수정</h3>
      {% if r.repairs %}
        {% for step in r.repairs %}
          <p class="muted">수정 {{ loop.index }}. 실행해 보니: {{ step.feedback }}</p>
          <pre>{{ step.sql }}</pre>
        {% endfor %}
      {% else %}<p class="muted">{{ '이 설정은 수정 단계를 쓰지 않습니다.' if not r.repair_rounds else '처음 만든 SQL이 문제없이 실행되어 고치지 않았습니다.' }}</p>{% endif %}
    </div>
  </div>
  {% endif %}
</main>
</body>
</html>
""")


def load_replay(folder: Path) -> tuple[dict, dict, dict]:
    """저장된 실행 기록을 읽는다: {설정: {문항 번호: 기록}}, {설정: {문항 번호: 맞았는지}}, 화면에 적을 설명."""
    saved, marks, newest = {}, {}, 0.0
    for key in LABELS:
        path = folder / f"{key}.jsonl"
        if not path.exists():
            continue
        saved[key] = {r["question_id"]: r for r in read_jsonl(path)}
        newest = max(newest, path.stat().st_mtime)
        items = folder / f"{key}.eval_items.jsonl"
        if items.exists():
            marks[key] = {i["question_id"]: bool(i["correct"]) for i in read_jsonl(items)}
    if not saved:
        sys.exit(f"[demo] {folder} 에 실행 기록(r1_names.jsonl 등)이 없습니다.")
    try:
        shown = folder.resolve().relative_to(PROJECT_ROOT)
    except ValueError:
        shown = folder
    day = datetime.fromtimestamp(newest, timezone(timedelta(hours=9))).strftime("%Y-%m-%d")   # 한국 시간
    return saved, marks, {"dir": str(shown), "detail": f"설정 {len(saved)}개, 문항 {max(map(len, saved.values())):,}개, {day} 실행"}


def create_app(model_key: str, split: str = "dev", base_url: str | None = None,
               replay_dir: str | Path | None = None) -> FastAPI:
    paths = load_paths()
    llm_cfg = yaml.safe_load(open(PROJECT_ROOT / "configs" / "models" / f"{model_key}.yaml"))
    if base_url:
        llm_cfg["base_url"] = base_url
    saved, marks, replay = load_replay(Path(replay_dir)) if replay_dir else ({}, {}, None)
    client = None if replay else make_client(llm_cfg)   # 기록을 다시 보여줄 때는 모델 서버를 쓰지 않는다

    pipelines = {}
    for key in LABELS:
        cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "exp" / f"{key}.yaml").read_text())
        pcfg = PipelineConfig(**cfg.get("pipeline", {}))
        pcfg.value_index_dir = pcfg.value_index_dir or paths["value_index_dir"]
        pipelines[key] = Pipeline(client, pcfg)

    by_db: dict[str, list[Example]] = {}
    for e in load_split(split, paths):
        by_db.setdefault(e.db_id, []).append(e)
    dbs = sorted(by_db)
    by_text = {(e.db_id, e.question.strip()): e for es in by_db.values() for e in es}

    def link(db: str, q: str, hint: str, config: str) -> str:
        return "/?" + urlencode({"db": db, "q": q, "hint": hint, "config": config})

    def render(db: str, q: str, hint: str, config: str, result: dict | None, notice: str = "") -> str:
        db = db if db in by_db else dbs[0]
        config = config if config in LABELS else "r5_repair"
        shown = by_db[db][:MAX_EXAMPLES_REPLAY if replay else MAX_EXAMPLES]
        examples = [{"question": e.question, "evidence": e.evidence, "mark": marks.get(config, {}).get(e.question_id)}
                    for e in shown]
        return PAGE.render(model=llm_cfg["model"], split=split, dbs=dbs, db=db, q=q, hint=hint, config=config,
                           labels=LABELS, examples=examples, link=link, r=result, max_rows=MAX_ROWS,
                           replay=replay, notice=notice)

    def view(t: dict, config: str, db_file: str) -> dict:
        """실행 기록 하나(새로 돌린 것이든 저장된 것이든)를 화면에 보여줄 값들로 바꾼다. SQL은 여기서 실행한다."""
        cfg = pipelines[config].cfg
        r = {"sql": t["pred_sql"], "error": t["error"], "latency": t["latency"], "llm_calls": t["llm_calls"],
             "prompt_tokens": t["prompt_tokens"], "completion_tokens": t["completion_tokens"],
             "matched": t["matched_values"], "value_retrieval": cfg.value_retrieval,
             "repairs": t["repairs"], "repair_rounds": cfg.repair_rounds,
             "first_sql": extract_sql_with_mode(t["raw_outputs"][0])[0] if t["raw_outputs"] else "",
             "ok": False, "exec_error": None, "columns": [], "rows": [], "more": False, "mark": None, "gold_sql": ""}
        if t["pred_sql"]:
            res = execute(db_file, t["pred_sql"], timeout=cfg.exec_timeout, max_rows=MAX_ROWS + 1)
            r.update(ok=res.ok, exec_error=res.error, columns=res.columns or [],
                     rows=(res.rows or [])[:MAX_ROWS], more=len(res.rows or []) > MAX_ROWS)
        return r

    def answer(db: str, q: str, hint: str, config: str) -> dict:
        """파이프라인을 한 번 돌리고 화면에 보여줄 값들을 모은다."""
        ex = Example(question_id=-1, db_id=db, question=q.strip(), evidence=hint.strip(), gold_sql="",
                     difficulty="", db_path=by_db[db][0].db_path)
        return view(trace_to_dict(pipelines[config].run(ex)), config, ex.db_path)

    def recorded(db: str, q: str, config: str) -> dict | None:
        """저장된 기록에서 같은 질문을 찾는다. 없으면 None."""
        ex = by_text.get((db, q.strip()))
        t = saved.get(config, {}).get(ex.question_id) if ex else None
        if t is None:
            return None
        return {**view(t, config, ex.db_path), "mark": marks.get(config, {}).get(ex.question_id), "gold_sql": ex.gold_sql}

    app = FastAPI(title="Text-to-SQL 데모")

    @app.get("/", response_class=HTMLResponse)
    def home(db: str = "", q: str = "", hint: str = "", config: str = "r5_repair"):
        return render(db, q, hint, config, None)

    @app.get("/ask", response_class=HTMLResponse)
    def ask(db: str = "", q: str = "", hint: str = "", config: str = "r5_repair"):
        if db not in by_db or config not in LABELS or not q.strip():
            return render(db, q, hint, config, None)
        if replay:
            found = recorded(db, q, config)
            if found is None:
                return render(db, q, hint, config, None, "이 질문을 이 설정으로 처리한 기록이 없습니다. 아래 질문 가운데 하나를 고르세요 "
                                                         "(새 질문에 답하려면 모델 서버를 띄우고 --replay 없이 실행합니다).")
            return render(db, q, by_text[(db, q.strip())].evidence, config, found)
        return render(db, q, hint, config, answer(db, q, hint, config))

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="coder7b", help="configs/models/<model>.yaml")
    ap.add_argument("--split", default="dev", help="DB 목록과 예시 질문을 가져올 split")
    ap.add_argument("--base-url", default=None, help="모델 서버 주소 (config의 llm.base_url 덮어쓰기)")
    ap.add_argument("--replay", nargs="?", const="", default=None, metavar="폴더",
                    help="모델을 돌리지 않고 저장된 실행 기록을 보여준다 (GPU 불필요). 폴더를 생략하면 results/<모델>/<split>")
    ap.add_argument("--host", default="127.0.0.1", help="기본은 이 서버 안에서만 접속 가능 (SSH 포트 전달로 본다)")
    ap.add_argument("--port", type=int, default=8472)
    args = ap.parse_args()
    replay_dir = None
    if args.replay is not None:
        replay_dir = Path(args.replay) if args.replay else PROJECT_ROOT / "results" / args.model / args.split
    how = f"저장된 실행 기록을 보여줍니다: {replay_dir}" if replay_dir else "모델 서버가 떠 있어야 질문에 답할 수 있습니다"
    print(f"[demo] http://{args.host}:{args.port}  ({how})", flush=True)
    uvicorn.run(create_app(args.model, args.split, args.base_url, replay_dir), host=args.host, port=args.port,
                log_level="warning")


if __name__ == "__main__":
    main()
