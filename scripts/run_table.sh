#!/usr/bin/env bash
# 결과표 실험을 단계별로 실행한다. 모델 서버가 먼저 떠 있어야 한다 (scripts/serve_vllm.sh).
#
#   bash scripts/run_table.sh check     # 1) traindev 50문항으로 실제 모델 동작 확인 (1번 줄, 5번 줄 설정)
#   bash scripts/run_table.sh r1        # 2) 1번 줄을 dev 전체로 실행하고 공개 수치(42.6)와 비교
#   bash scripts/run_table.sh rest      # 3) 2~6번 줄, 그리고 1번 줄을 한 번 더
#   bash scripts/run_table.sh latency   # 4) 응답 시간: 한 번에 한 문항씩 약 50문항 (1번 줄, 5번 줄)
#   bash scripts/run_table.sh table     # 5) 결과표를 만들어 README에 넣는다
#   DIAG_TAG=nocache bash scripts/run_table.sh diag
#                                       # 0) 서빙 조건 진단 (응답이 깨지는 문제. README 참고).
#                                       #    1번 줄을 두 번, 4번 줄을 한 번 돌려 results/$MODEL/diag_<태그>/ 에 둔다.
#                                       #    깨진 응답 수와 두 번 돌린 1번 줄의 일치율을 보여준다
#
# 2)의 비교 결과가 기준을 벗어나면 3)으로 넘어가지 말고 원인부터 찾는다 (plan_v3.md 2.6절).
# 중간에 끊겨도 같은 명령을 다시 실행하면 끝난 문항은 건너뛴다.
#
# 환경 변수: MODEL(기본 coder7b), WORKERS(기본 32), BASE_URL(서버를 다른 포트로 띄웠을 때),
#            점검용으로 SPLIT, LIMIT, OUT_DIR 를 바꿀 수 있다 (scripts/smoke_test.sh 가 쓴다).
set -euo pipefail

cd "$(dirname "$0")/.."
# 이 서버에만 해당하는 설정(가상환경, 모델과 캐시 위치 등)은 configs/local.env 에 둔다. git에 올리지 않는다
# (configs/local.env.example 참고). 없으면 지금 셸의 python과 환경 변수를 그대로 쓴다.
[ -f configs/local.env ] && source configs/local.env
[ -n "${VENV:-}" ] && source "$VENV/bin/activate"

STAGE=${1:?단계: diag | check | r1 | rest | latency | table}
MODEL=${MODEL:-coder7b}
WORKERS=${WORKERS:-32}
SPLIT=${SPLIT:-dev}
REFERENCE_EX=42.6   # 1번 줄과 비슷한 조건에서 보고된 값 (arXiv 2606.29733)

COMMON=(--model "$MODEL")
[ -n "${BASE_URL:-}" ] && COMMON+=(--base-url "$BASE_URL")
LIMIT_ARGS=()
[ -n "${LIMIT:-}" ] && LIMIT_ARGS=(--limit "$LIMIT")

out_of() {  # $1: split, $2: 출력 이름
  echo "${OUT_DIR:-results/$MODEL/$1}/$2.jsonl"
}

run_one() {  # $1: config 이름, $2: split, 나머지: run.py에 더 줄 옵션
  local cfg=$1 split=$2; shift 2
  local out; out=$(out_of "$split" "$cfg")
  echo "===== $cfg ($split) ====="
  python scripts/run.py "${COMMON[@]}" --config "configs/exp/$cfg.yaml" --split "$split" \
      --workers "$WORKERS" --out "$out" "$@"
}

eval_one() {  # $1: 출력 이름, $2: split, 나머지: evaluate.py에 더 줄 옵션
  local name=$1 split=$2; shift 2
  python scripts/evaluate.py "$(out_of "$split" "$name")" --split "$split" "$@"
}

case "$STAGE" in
  check)
    for cfg in r1_names r5_repair; do
      run_one "$cfg" traindev --limit "${LIMIT:-50}"
      eval_one "$cfg" traindev --limit "${LIMIT:-50}"
    done
    echo "[확인할 것] 위에 [주의] 줄이 없는지, 그리고 결과 파일의 raw_outputs 몇 개를 열어 모델이 SQL을 코드 블록으로 답하는지 본다."
    ;;
  r1)
    run_one r1_names "$SPLIT" "${LIMIT_ARGS[@]}"
    eval_one r1_names "$SPLIT" "${LIMIT_ARGS[@]}"
    python - "$(out_of "$SPLIT" r1_names)" "$REFERENCE_EX" <<'PY'
import json, sys
ex = json.load(open(sys.argv[1].replace(".jsonl", ".eval.json")))["overall"]["ex"] * 100
ref = float(sys.argv[2]); diff = ex - ref
if diff < -5:
    msg = "공개 수치보다 5점 넘게 낮습니다. 다른 줄을 돌리기 전에 원인을 찾으세요 (SQL 추출, 잘린 응답, 프롬프트)."
elif diff > 10:
    msg = "공개 수치보다 10점 넘게 높습니다. 정답이 프롬프트로 새는 곳이 없는지 확인하세요."
else:
    msg = "공개 수치와 비슷한 수준입니다. 다음 단계(rest)로 넘어가도 됩니다."
print(f"[비교] 1번 줄 EX {ex:.1f} / 공개 수치 {ref} (차이 {diff:+.1f}점). {msg}")
PY
    ;;
  rest)
    for cfg in r2_ddl r3_rich r4_value r5_repair r6_no_evidence; do
      run_one "$cfg" "$SPLIT" "${LIMIT_ARGS[@]}"
      eval_one "$cfg" "$SPLIT" "${LIMIT_ARGS[@]}"
    done
    run_one r1_names "$SPLIT" "${LIMIT_ARGS[@]}" --out "$(out_of "$SPLIT" r1_names_rep2)"
    eval_one r1_names_rep2 "$SPLIT" "${LIMIT_ARGS[@]}"
    ;;
  latency)
    # 표의 실행은 여러 문항을 동시에 처리해서 대기 시간이 섞인다. 응답 시간은 한 번에 한 문항씩 따로 잰다.
    for cfg in r1_names r5_repair; do
      WORKERS=1 run_one "$cfg" "$SPLIT" "${LIMIT_ARGS[@]}" --every "${EVERY:-30}" --out "$(out_of "$SPLIT" "${cfg}_lat")"
    done
    ;;
  diag)
    D="results/$MODEL/diag_${DIAG_TAG:?DIAG_TAG 를 주세요 (예: nocache, cache_w8). 서버를 띄운 조건을 적는다}"
    mkdir -p "$D"
    run_one r1_names "$SPLIT" "${LIMIT_ARGS[@]}" --out "$D/r1_a.jsonl"
    run_one r1_names "$SPLIT" "${LIMIT_ARGS[@]}" --out "$D/r1_b.jsonl"
    run_one r4_value "$SPLIT" "${LIMIT_ARGS[@]}" --out "$D/r4.jsonl"
    for n in r1_a r1_b r4; do
      echo "----- $n -----"
      python scripts/evaluate.py "$D/$n.jsonl" --split "$SPLIT" "${LIMIT_ARGS[@]}" | grep -E '^EX|주의'
    done
    python - "$D" <<'PY'
import json, sys
sys.path.insert(0, "src")
from t2s.evaluation import corrupted_outputs, load_traces
d = sys.argv[1]
a, b, r4 = (load_traces(f"{d}/{n}.jsonl") for n in ("r1_a", "r1_b", "r4"))
ids = sorted(set(a) & set(b))
same = sum(a[i]["raw_outputs"] == b[i]["raw_outputs"] for i in ids)
bad = {n: sum(1 for t in x.values() if corrupted_outputs(t)) for n, x in (("r1_a", a), ("r1_b", b), ("r4", r4))}
print(f"[진단] 1번 줄 두 실행의 응답이 같은 문항: {same}/{len(ids)} ({same / max(1, len(ids)) * 100:.1f}%). "
      "처음 실행(prefix caching 켬, 동시 32문항, KV 캐시 부족)에서는 1,216/1,534 (79.3%)")
print(f"[진단] 깨진 응답: 1번 줄 {bad['r1_a']} / {bad['r1_b']}, 4번 줄 {bad['r4']}. "
      "처음 실행에서는 8 / 9, 26")
if sum(bad.values()) == 0:
    print("[진단] 깨진 응답이 없습니다. 이 서버 조건으로 결과표 여섯 줄을 다시 돌려도 됩니다 (README의 \"다시 돌리는 순서\").")
else:
    print("[진단] 깨진 응답이 남아 있습니다. 서버 조건을 바꿔(동시 처리 수, MEM_GB) 다른 DIAG_TAG 로 한 번 더 진단하세요.")
PY
    ;;
  table)
    if [ -n "${OUT_DIR:-}" ]; then
      python scripts/make_table.py --dir "$OUT_DIR"
    else
      python scripts/make_table.py --model "$MODEL" --split "$SPLIT" --write
    fi
    ;;
  *) echo "모르는 단계: $STAGE"; exit 1 ;;
esac
