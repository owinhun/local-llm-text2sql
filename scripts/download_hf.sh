#!/usr/bin/env bash
# Hugging Face 다운로드 (멈춤 감시 + 자동 재시작)
#
# 사용법:
#   bash scripts/download_hf.sh Qwen/Qwen2.5-Coder-7B-Instruct models/Qwen2.5-Coder-7B-Instruct
#   bash scripts/download_hf.sh birdsql/bird_mini_dev data/bird/mini_dev dataset
#
# 배경: 이 서버에서는 Xet 전송(hf_xet)이 중간에 멈춘 채 끝나지 않는 일이 있었다.
#       그래서 Xet을 끄고 일반 HTTP로 받으며, 5분간 용량 변화가 없으면 프로세스를 죽이고 이어받는다.
set -u

REPO=${1:?repo id}
DIR=${2:?local dir}
TYPE=${3:-model}
HF=${HF:-/home/researcher/.venv/bin/hf}
STALL_SEC=${STALL_SEC:-300}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-50}

export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=60

mkdir -p "$DIR"
LOG="${DIR%/}.log"

for attempt in $(seq 1 "$MAX_ATTEMPTS"); do
  "$HF" download "$REPO" --repo-type "$TYPE" --local-dir "$DIR" >> "$LOG" 2>&1 &
  pid=$!
  last=-1
  idle=0
  while kill -0 "$pid" 2>/dev/null; do
    sleep 30
    cur=$(du -sb "$DIR" 2>/dev/null | cut -f1)
    if [ "$cur" = "$last" ]; then
      idle=$((idle + 30))
    else
      idle=0
      last=$cur
    fi
    if [ "$idle" -ge "$STALL_SEC" ]; then
      echo "[watchdog] $(date -u +%FT%TZ) ${STALL_SEC}초 동안 진행 없음 → 재시작 (attempt $attempt, ${cur} bytes)"
      kill "$pid" 2>/dev/null
      sleep 3
      kill -9 "$pid" 2>/dev/null
      break
    fi
  done
  if wait "$pid"; then
    echo "DONE $REPO ($(du -sh "$DIR" | cut -f1), attempt $attempt)"
    exit 0
  fi
  echo "[retry] $(date -u +%FT%TZ) attempt $attempt 종료, 이어받기 재시도"
  sleep 5
done

echo "FAILED $REPO after $MAX_ATTEMPTS attempts"
exit 1
