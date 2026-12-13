#!/usr/bin/env bash
# vLLM OpenAI 호환 서버 실행 (GPU 필요)
#
# 사용법:
#   bash scripts/serve_vllm.sh coder7b                 # GPU 2번, 포트 8471
#   GPUS=3 bash scripts/serve_vllm.sh coder7b
#   GPUS=2,3 bash scripts/serve_vllm.sh coder32b       # tensor parallel 2
#   DRY_RUN=1 bash scripts/serve_vllm.sh coder7b       # 실행하지 않고 계산된 설정만 출력 (GPU를 쓰지 않음)
#   PREFIX_CACHING=0 bash scripts/serve_vllm.sh coder7b  # prefix caching 끄기 (결과표는 이 설정으로 냈다. README 참고)
#
# 기본 GPU는 2, 3번 (다른 GPU는 비어 있는지 확인하고 허락받은 뒤 사용)
#
# GPU 메모리 (MEM_GB):
#   이 서버가 GPU 한 장에서 쓸 메모리(GiB). 기본값은 모델마다 다르다 (아래 case 문).
#   다른 작업이 돌고 있는 GPU에서는 "그 작업이 지금 쓰는 양 + MEM_GB"까지만 쓴다.
#   vLLM 0.8.5의 --gpu-memory-utilization 은 이 서버만의 몫이 아니라 GPU 전체 사용량의 상한이다.
#   0.9 같은 고정값을 주면 남은 메모리를 거의 다 가져가서, 같이 도는 작업이 메모리를 조금만 더 쓰려 해도
#   그 작업이 죽을 수 있다. 그래서 고정값 대신 지금 사용량을 보고 상한을 계산한다.
#   GPU_UTIL 을 직접 주면 계산하지 않고 그 값을 쓴다.
set -euo pipefail

MODEL_KEY=${1:?model key: coder7b | coder32b | qwen3_8b}
GPUS=${GPUS:-2}
PORT=${PORT:-8471}
MAX_LEN=${MAX_LEN:-16384}
HEADROOM_GB=${HEADROOM_GB:-4}   # 계산한 상한 위로 이만큼은 비어 있어야 시작한다

case "${PREFIX_CACHING:-1}" in
  1) PREFIX_CACHE_FLAG=--enable-prefix-caching ;;
  0) PREFIX_CACHE_FLAG=--no-enable-prefix-caching ;;   # vLLM 0.8.5 V1 엔진은 기본으로 켜므로 명시해서 끈다
  *) echo "[serve] PREFIX_CACHING 은 0 또는 1 이어야 합니다."; exit 2 ;;
esac

cd "$(dirname "$0")/.."
# 이 서버에만 해당하는 설정(가상환경, 모델과 캐시 위치 등)은 configs/local.env 에 둔다. git에 올리지 않는다
# (configs/local.env.example 참고). 없으면 지금 셸의 python과 환경 변수를 그대로 쓴다.
[ -f configs/local.env ] && source configs/local.env
[ -n "${VENV:-}" ] && source "$VENV/bin/activate"

TP=$(echo "$GPUS" | tr ',' '\n' | wc -l)

case "$MODEL_KEY" in
  coder7b)  MODEL=${CODER7B_PATH:-Qwen/Qwen2.5-Coder-7B-Instruct};  NAME=coder7b;  DEFAULT_MEM=24 ;;   # 가중치 14.2GiB
  coder32b) MODEL=${CODER32B_PATH:-Qwen/Qwen2.5-Coder-32B-Instruct}; NAME=coder32b                      # 가중치 61.0GiB
            if [ "$TP" -eq 1 ]; then DEFAULT_MEM=73; else DEFAULT_MEM=40; fi ;;
  qwen3_8b) MODEL=Qwen/Qwen3-8B; NAME=qwen3_8b; DEFAULT_MEM=26 ;;                             # 가중치 15.3GiB
  *) echo "unknown model key: $MODEL_KEY"; exit 1 ;;
esac

# 포트가 이미 쓰이고 있으면 모델을 올리기 전에 멈춘다
if python - "$PORT" <<'EOF'
import socket, sys
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try:
    s.bind(("0.0.0.0", int(sys.argv[1])))
except OSError:
    sys.exit(0)   # 사용 중
sys.exit(1)
EOF
then
  echo "[serve] 포트 $PORT 가 이미 사용 중입니다. PORT=다른번호 로 실행하고, run.py에는 --base-url http://localhost:다른번호/v1 을 주세요."
  exit 1
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID   # nvidia-smi의 GPU 번호와 같은 순서를 쓰게 한다
export CUDA_VISIBLE_DEVICES=$GPUS

if [ -z "${GPU_UTIL:-}" ]; then
  MEM_GB=${MEM_GB:-$DEFAULT_MEM}
  # 선택한 GPU마다 (지금 사용량 + MEM_GB) / 전체 를 구하고 그중 큰 값을 상한으로 쓴다
  GPU_UTIL=$(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits \
    | awk -F', *' -v gpus="$GPUS" -v mem="$MEM_GB" -v head="$HEADROOM_GB" '
        BEGIN { n = split(gpus, g, ","); for (i = 1; i <= n; i++) want[g[i]] = 1; u = 0; found = 0 }
        ($1 in want) {
          found++
          printf "[serve] GPU %s: 지금 %.1fGiB 사용 중 / 전체 %.1fGiB, 이 서버 몫 %sGiB\n", $1, $2/1024, $3/1024, mem > "/dev/stderr"
          if ($2 + (mem + head) * 1024 > $3) { printf "[serve] GPU %s 에 여유가 부족합니다 (필요 %sGiB + 여유 %sGiB)\n", $1, mem, head > "/dev/stderr"; bad = 1 }
          x = ($2 + mem * 1024) / $3; if (x > u) u = x
        }
        END { if (found != n || bad) print "FAIL"; else printf "%.3f", u }')
  if [ "$GPU_UTIL" = "FAIL" ]; then
    echo "[serve] 시작하지 않습니다. 다른 GPU를 고르거나 MEM_GB 를 줄이세요 (줄이면 run.py의 --workers 도 낮춰야 합니다)."
    exit 1
  fi
fi

CMD=(vllm serve "$MODEL"
  --served-model-name "$NAME"
  --tensor-parallel-size "$TP"
  --max-model-len "$MAX_LEN"
  --gpu-memory-utilization "$GPU_UTIL"
  --generation-config vllm
  "$PREFIX_CACHE_FLAG"
  --port "$PORT")
# --generation-config vllm: 요청에 없는 샘플링 값을 모델 폴더의 generation_config.json
# (repetition_penalty 1.1 등)에서 가져오지 않게 한다. 클라이언트도 값을 명시해서 보내지만 이중으로 막아 둔다.

echo "[serve] $NAME on GPU $GPUS (tp=$TP) port $PORT gpu-memory-utilization $GPU_UTIL"
if [ -n "${DRY_RUN:-}" ]; then
  echo "[serve] DRY_RUN: ${CMD[*]}"
  exit 0
fi
mkdir -p "$XDG_CACHE_HOME"
exec "${CMD[@]}"
