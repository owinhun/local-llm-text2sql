#!/usr/bin/env bash
# GPU 없이 실행 경로 전체 점검: 가짜 LLM 서버 → run.py → evaluate.py → 결과표, 실패 문항 시트, 데모
#
#   bash scripts/smoke_test.sh            # 모든 실험 설정을 traindev 40문항으로 점검
#   LIMIT=200 bash scripts/smoke_test.sh
#
# 가짜 서버는 정답 SQL을 돌려주므로 모든 설정에서 EX 100.00이 나와야 한다.
# 정답을 실제 모델이 낼 법한 지저분한 형태로 돌려주는 서버로도 한 번 확인한다.
# GPU 실험을 시작하기 전에 한 번 돌려서, GPU 시간을 스크립트 오류에 쓰지 않도록 한다.
set -euo pipefail

cd "$(dirname "$0")/.."
# 이 서버에만 해당하는 설정(가상환경, 모델과 캐시 위치 등)은 configs/local.env 에 둔다. git에 올리지 않는다
# (configs/local.env.example 참고). 없으면 지금 셸의 python과 환경 변수를 그대로 쓴다.
[ -f configs/local.env ] && source configs/local.env
[ -n "${VENV:-}" ] && source "$VENV/bin/activate"

PORT=${PORT:-8999}
DEMO_PORT=$((PORT - 1))
LIMIT=${LIMIT:-40}
SPLIT=${SPLIT:-traindev}
OUT=results/_smoke
URL="http://127.0.0.1:$PORT/v1"
SERVER=
DEMO=

wait_for() {  # $1: 주소. 응답할 때까지 기다린다
  for _ in $(seq 1 150); do
    curl -s "$1" >/dev/null 2>&1 && return 0
    sleep 0.2
  done
  return 1
}

start_server() {  # $1: 응답 형태 (plain | messy)
  [ -n "$SERVER" ] && { kill "$SERVER" 2>/dev/null || true; wait "$SERVER" 2>/dev/null || true; }
  python scripts/fake_llm_server.py --split "$SPLIT" --port "$PORT" --style "$1" &
  SERVER=$!
  wait_for "$URL/models" || { echo "가짜 서버가 뜨지 않았습니다"; exit 1; }
}
trap '[ -n "$SERVER" ] && kill $SERVER 2>/dev/null || true; [ -n "$DEMO" ] && kill $DEMO 2>/dev/null || true' EXIT

fail=0
check() {  # $1: config 파일, $2: 출력 이름
  python scripts/run.py --model coder7b --config "$1" --split "$SPLIT" --limit "$LIMIT" \
      --base-url "$URL" --out "$OUT/$2.jsonl" >"$OUT/$2.log" 2>&1 \
    || { echo "FAIL(run)  $2  ($(tail -1 "$OUT/$2.log"))"; fail=1; return; }
  ex=$(python scripts/evaluate.py "$OUT/$2.jsonl" --split "$SPLIT" --limit "$LIMIT" | head -1)
  case "$ex" in
    "EX = 100.00"*) echo "ok         $2  ($ex)" ;;
    *) echo "FAIL(EX)   $2  ($ex)"; fail=1 ;;
  esac
}

step() {  # $1: 이름, 나머지: 실행할 명령. 성공 여부만 한 줄로 보여주고 출력은 로그에 남긴다
  local name=$1; shift
  if "$@" >"$OUT/$name.log" 2>&1; then
    echo "ok         $name"
  else
    echo "FAIL       $name  ($(tail -1 "$OUT/$name.log"))"; fail=1
  fi
}

rm -rf "$OUT"; mkdir -p "$OUT"

# ---- 1. 실험 설정 전부 ------------------------------------------------------
start_server plain
for cfg in configs/exp/*.yaml; do
  check "$cfg" "$(basename "$cfg" .yaml)"
done
start_server messy
check configs/exp/r5_repair.yaml messy_r5_repair

# ---- 2. 결과표 실험 묶음과 결과표 --------------------------------------------
start_server plain
table_stage() {
  BASE_URL=$URL OUT_DIR=$OUT/table SPLIT=$SPLIT LIMIT=$LIMIT EVERY=5 bash scripts/run_table.sh "$1"
}
for stage in r1 rest latency; do
  step "table_$stage" table_stage "$stage"
done
step table_make table_stage table
rows=$(grep -c "100.0 (100.0 ~ 100.0)" "$OUT/table_make.log" || true)
[ "$rows" -eq 6 ] && grep -q "응답 시간" "$OUT/table_make.log" && grep -q "한 번 더 돌린 결과" "$OUT/table_make.log" \
  || { echo "FAIL       결과표 내용 (100점인 줄 $rows개. $OUT/table_make.log 확인)"; fail=1; }

# ---- 3. 틀린 문항 시트 (예측 일부를 일부러 망가뜨려서 만든다) ------------------
python - "$OUT/r5_repair.jsonl" "$OUT/broken.jsonl" <<'PY'
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1])]
for i, r in enumerate(rows):
    if i % 3 == 0:
        r["pred_sql"] = "SELECT no_such_column FROM sqlite_master" if i % 2 else "SELECT -12345"
with open(sys.argv[2], "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in rows)
PY
ex=$(python scripts/evaluate.py "$OUT/broken.jsonl" --split "$SPLIT" --limit "$LIMIT" | head -1)
case "$ex" in "EX = 100.00"*) echo "FAIL       망가뜨린 예측이 100점으로 평가됨"; fail=1 ;; esac
step failure_sheet python scripts/failure_sheet.py "$OUT/broken.jsonl" --split "$SPLIT" --n 5 --out "$OUT/failures.md"
[ "$(grep -c '^## ' "$OUT/failures.md" 2>/dev/null || true)" -eq 5 ] \
  || { echo "FAIL       틀린 문항 시트에 5문항이 들어 있지 않음"; fail=1; }

# ---- 4. 데모 화면 -----------------------------------------------------------
python scripts/demo_app.py --model coder7b --split "$SPLIT" --base-url "$URL" --port "$DEMO_PORT" >"$OUT/demo.log" 2>&1 &
DEMO=$!
if wait_for "http://127.0.0.1:$DEMO_PORT/"; then
  step demo python - "$DEMO_PORT" "$SPLIT" <<'PY'
import html, sys, urllib.parse, urllib.request
sys.path.insert(0, "src")
from t2s.data import load_split
from t2s.sqlexec import execute

port, split = sys.argv[1], sys.argv[2]
get = lambda path: urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=120).read().decode()
assert "Text-to-SQL 데모" in get("/"), "첫 화면이 열리지 않음"
checked = 0
for e in load_split(split):
    if checked == 3:
        break
    gold = execute(e.db_path, e.gold_sql)
    if not gold.rows:
        continue
    for config in ("r1_names", "r5_repair"):
        page = get("/ask?" + urllib.parse.urlencode({"db": e.db_id, "q": e.question, "hint": e.evidence, "config": config}))
        text = html.unescape(page)  # 화면에는 따옴표 등이 HTML 표기로 바뀌어 들어간다
        assert e.gold_sql in text, f"문항 {e.question_id} ({config}): 화면에 SQL이 없음"
        assert "<table>" in page and "실행 실패" not in page, f"문항 {e.question_id} ({config}): 결과 표가 없음"
        assert str(gold.rows[0][0]) in text, f"문항 {e.question_id} ({config}): 결과 값이 화면에 없음"
    checked += 1
assert checked == 3
print("데모: 질문 3개 × 설정 2개 확인")
PY
else
  echo "FAIL       데모 서버가 뜨지 않음 ($(tail -1 "$OUT/demo.log"))"; fail=1
fi
kill "$DEMO" 2>/dev/null || true; wait "$DEMO" 2>/dev/null || true; DEMO=

# 저장된 실행 기록을 다시 보여주는 방식: 모델 서버 없이 같은 화면이 나와야 한다 (없는 주소를 줘서 서버를 쓰지 않는지 본다)
python scripts/demo_app.py --model coder7b --split "$SPLIT" --replay "$OUT" --base-url "http://127.0.0.1:1/v1" \
    --port "$DEMO_PORT" >"$OUT/demo_replay.log" 2>&1 &
DEMO=$!
if wait_for "http://127.0.0.1:$DEMO_PORT/"; then
  step demo_replay python - "$DEMO_PORT" "$SPLIT" <<'PY'
import html, sys, urllib.parse, urllib.request
sys.path.insert(0, "src")
from t2s.data import load_split

port, split = sys.argv[1], sys.argv[2]
get = lambda path: html.unescape(urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=120).read().decode())
ask = lambda db, q, config: get("/ask?" + urllib.parse.urlencode({"db": db, "q": q, "hint": "", "config": config}))
e = load_split(split)[0]
assert "저장된 실행 기록을 다시 보여주는 화면" in get("/"), "첫 화면에 안내가 없음"
for config in ("r1_names", "r5_repair"):
    page = ask(e.db_id, e.question, config)
    assert e.gold_sql in page and "저장된 채점 결과: 실행 결과가 정답과 같음" in page and "정답 SQL 보기" in page, config
assert "처리한 기록이 없습니다" in ask(e.db_id, "A question that is not in the dataset?", "r5_repair")
print("데모(저장된 기록): 설정 2개와 기록이 없는 질문 확인")
PY
else
  echo "FAIL       데모 서버(저장된 기록)가 뜨지 않음 ($(tail -1 "$OUT/demo_replay.log"))"; fail=1
fi

[ "$fail" -eq 0 ] && echo "SMOKE TEST PASSED" || { echo "SMOKE TEST FAILED"; exit 1; }
