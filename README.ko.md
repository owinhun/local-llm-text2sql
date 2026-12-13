# Local LLM Text-to-SQL

[English](README.md) | **한국어**

자연어 질문을 SQLite 쿼리로 바꿔 실행하는 Text-to-SQL 파이프라인입니다. **로컬 오픈소스 LLM**(Qwen2.5-Coder-7B-Instruct, vLLM 서빙)만 씁니다.
파이프라인의 각 단계를 설정으로 켜고 끌 수 있고, 단계마다의 효과를 **BIRD dev 전체(1,534문항)**에서 측정했습니다.

## 결과

BIRD dev 실행 정확도(EX). 모델은 Qwen2.5-Coder-7B-Instruct, greedy 디코딩입니다. 각 줄은 바로 위 줄에 단계를 하나씩 더한 것입니다.

| 줄 | 설정 | EX (95% 신뢰구간) | 앞 줄 대비 | 문항당 토큰 | LLM 호출 |
|---|---|---|---|---|---|
| 1 | 테이블과 컬럼 이름만 | 45.0 (42.6 ~ 47.5) | | 444 | 1.00 |
| 2 | + 타입과 키 (CREATE TABLE) | 51.2 (48.9 ~ 53.6) | +6.3 (+4.6 ~ +8.0) | 765 | 1.00 |
| 3 | + 컬럼 설명과 예시값 | 54.1 (51.6 ~ 56.6) | +2.9 (+1.0 ~ +4.6) | 3,763 | 1.00 |
| 4 | + value grounding | 55.9 (53.5 ~ 58.3) | +1.8 (+0.8 ~ +2.9) | 3,790 | 1.00 |
| 5 | + 실행 기반 수정 (**최종**) | **58.3** (55.9 ~ 60.6) | +2.3 (+1.5 ~ +3.2) | 4,778 | 1.25 |
| 6 | 최종 설정에서 BIRD 힌트(evidence) 제거 | **49.4** (46.9 ~ 52.0) | 5번 줄 대비 -8.9 (-10.9 ~ -7.0) | 4,915 | 1.28 |

- **모든 단계가 효과가 있었고**, 같은 문항끼리 비교한 95% 신뢰구간이 모두 0보다 큽니다. 가장 큰 효과는 스키마를 제대로 알려 준 것(타입과 키, +6.3)입니다.
- **실행 기반 수정**은 4번 줄에서 틀린 문항 43개를 고쳤고, 맞던 문항 7개를 망가뜨렸습니다.
- **5번과 6번 줄은 조건이 다릅니다.** BIRD는 문항마다 사람이 쓴 힌트를 줍니다. 실제 사용자는 힌트를 주지 않으므로 힌트가 없는 점수(49.4)가 더 현실적인 값입니다.
- **공개 수치와의 비교:** 1번 줄(45.0)은 비슷한 조건에서 같은 모델에 보고된 42.6과 몇 점 차이입니다([arXiv:2606.29733](https://arxiv.org/abs/2606.29733), Table 2). 프롬프트가 같지 않으므로 논문을 재현한 것이 아니라, 실험 장치가 정상인지 확인한 것입니다.
- **실행 간 차이:** 1번 줄을 두 번 돌린 결과는 45.0과 45.0이었습니다.
- **응답 시간** (한 번에 한 문항씩): 1번 줄 평균 0.7초, 5번 줄 평균 1.9초 (중앙값 1.0초).

신뢰구간은 문항 단위 bootstrap이고, "앞 줄 대비"는 같은 문항끼리 비교한 값입니다. 실행 기록과 문항별 결과는 `results/coder7b/dev/`에 있습니다.

## 파이프라인

```text
질문 (+ 힌트)
  → 스키마 표현: 이름만 / CREATE TABLE / + 컬럼 설명과 예시값
  → value grounding: 질문 속 표현과 일치하는 DB 값을 찾아 컬럼 옆에 표시
  → LLM이 SQL 생성
  → 읽기 전용으로 실행. 오류나 빈 결과면 그 내용을 보여 주고 다시 생성 (최대 2회)
  → 시도한 SQL 중 실행 결과가 가장 나은 것을 최종 SQL로
```

| 단계 | 위치 | 내용 |
|---|---|---|
| 스키마 표현 | `src/t2s/schema.py` | SQLite 스키마를 읽어 이름만, 또는 타입과 키가 있는 CREATE TABLE로 씀. BIRD 설명 파일의 컬럼 설명과 예시값을 선택적으로 붙임 |
| value grounding | `src/t2s/modules/value_index.py` | DB의 텍스트 값에 대한 토큰 역색인과 퍼지 매칭(rapidfuzz). 찾은 값을 프롬프트에 적음 |
| 생성 | `src/t2s/llm.py`, `prompts.py` | vLLM용 OpenAI 호환 클라이언트. 응답에서 SQL을 안정적으로 추출 |
| 실행과 수정 | `src/t2s/sqlexec.py`, `pipeline.py` | 별도 프로세스에서 타임아웃을 두고 읽기 전용으로 실행. 오류나 빈 결과를 알려 주고 다시 생성 |
| 평가 | `src/t2s/evaluation.py` | BIRD 방식의 실행 결과 비교, bootstrap 신뢰구간, 설정 간 비교 |

결과표의 각 줄은 `configs/exp/`의 설정 파일 하나입니다(`r1_names.yaml` … `r6_no_evidence.yaml`).

## 수치를 믿을 수 있게 한 것
- **BIRD dev는 최종 실행에만 썼습니다.** 프롬프트와 코드를 고칠 때는 BIRD train에서 뽑은 200문항(`data/traindev_200.json`)으로만 확인했습니다. 이 200문항의 DB는 dev와 겹치지 않습니다.
- **평가가 실험 장치의 문제를 숨기지 않고 알립니다.** 평가 요약마다 다음 수를 보여 줍니다. 0이 아니면 점수가 모델이 아니라 장치 문제를 반영한 것일 수 있습니다.
  - 잘린 응답
  - 코드 블록 밖에서 추출한 SQL
  - 실행 오류
  - 예측이 없는 문항
  - 깨진 응답
- **GPU 없이 테스트합니다.** 단위 테스트가 스키마 표현, SQL 추출, 실행, 평가, 수정 루프를 확인합니다. smoke test는 가짜 LLM 서버로 모든 설정을 끝까지 돌립니다. 일부러 지저분한 형식으로 답하는 서버도 포함합니다.

### 첫 결과를 왜곡한 서빙 문제
첫 전체 실행은 전체 점수만 보면 그럴듯했지만, 일부 줄이 이상했습니다. 컬럼 설명을 넣으면 오히려 떨어지고(-0.5), 실행 기반 수정이 +7.9나 올린 것처럼 보였습니다.

원본 응답을 보니 greedy인데도 일부 응답이 깨져 있었습니다(`SELECTSELECT`, `FROM FROM`, `` ```sql `` 만 쓰고 끝남). 한 실행 안에서 한두 DB에 몰려 있었고, 어떤 DB는 줄 사이에서 84.5에서 22.5로 떨어졌습니다.

- 서버는 prefix caching을 켠 채 32개 요청을 동시에 처리했고, KV 캐시(66,800토큰)가 긴 프롬프트를 쓰는 줄에서 꽉 찼습니다.
- 한 번에 한 요청씩 보낸 실행에서는 깨진 응답이 없었습니다.
- prefix caching을 끄고 KV 캐시를 늘려 진단했더니 깨진 응답이 0건이 됐습니다. 같은 실행을 두 번 했을 때 응답 일치율도 79.3%에서 93.1%로 올랐습니다.
- 그 조건으로 여섯 줄을 모두 다시 돌렸습니다. 줄마다 40~133문항의 정답 여부가 바뀌었고, 거의 모두 틀림에서 맞음으로 바뀌었습니다.

지금은 평가가 깨진 응답 수를 자동으로 셉니다(`src/t2s/evaluation.py`의 `looks_corrupted`). `scripts/serve_vllm.sh`에 `PREFIX_CACHING=0` 옵션이 있고, `scripts/run_table.sh diag`로 같은 진단을 다시 할 수 있습니다. 위 결과표에는 깨진 응답이 없습니다.

## 한계
- **모델 하나, 줄마다 한 번 실행했습니다.** 다른 모델 계열이나 크기와는 비교하지 않았습니다.
- **힌트의 영향이 큽니다.** 대표 수치 58.3은 BIRD의 문항별 힌트를 쓴 값이고, 힌트가 없으면 49.4입니다.
- **스키마가 깁니다.** 설명과 예시값을 넣으면 문항당 약 3,800토큰입니다. 스키마를 줄이는 단계는 쓰지 않았습니다. schema linking 설정(`configs/exp/opt_schema_link.yaml`)은 있지만 결과표에는 넣지 않았습니다.
- **BIRD 정답이 완벽하지 않습니다.** 틀린 것으로 채점된 답 중 일부는 맞다고 볼 수도 있지만, 따로 보정하지 않았습니다.


## 재현

필요한 것: Python 3.10 이상. GPU(7B 모델에 약 24GB 여유)는 LLM 서버에만 필요하고, 나머지는 모두 CPU에서 돕니다.

```bash
pip install -e .
pip install pytest vllm==0.8.5 fastapi uvicorn jinja2    # 테스트, 서버, 데모

pytest -q                                # BIRD 데이터가 필요한 테스트는 데이터를 받기 전까지 건너뜀
bash scripts/smoke_test.sh               # 가짜 LLM 서버로 모든 설정을 끝까지 실행

# BIRD 데이터 (https://bird-bench.github.io/): dev와 train을 data/bird/ 아래에 둔다 (configs/paths.yaml 참고)
python scripts/build_value_index.py --split dev

PREFIX_CACHING=0 MEM_GB=60 GPUS=0 bash scripts/serve_vllm.sh coder7b   # vLLM 서버, 포트 8471
bash scripts/run_table.sh check          # traindev 50문항으로 실제 모델 동작 확인
bash scripts/run_table.sh r1             # 1번 줄을 dev 전체로 돌리고 공개 수치와 비교
bash scripts/run_table.sh rest           # 2~6번 줄, 1번 줄 반복
bash scripts/run_table.sh latency
bash scripts/run_table.sh table          # 결과표 생성

python scripts/demo_app.py --model coder7b   # 데모 화면: 질문 → SQL → 실행 결과와 중간 과정
```

컴퓨터마다 다른 설정(가상환경, 모델 폴더, 데이터 위치)은 git에 올리지 않는 `configs/local.env`와 `configs/paths.local.yaml`에 둡니다. `configs/local.env.example`을 참고하세요.

## 저장소 구성

```text
configs/
  paths.yaml            데이터 위치
  models/               LLM 서버 설정
  exp/                  결과표 줄마다의 설정 (r1~r6)과 선택 설정 (opt_*)
data/traindev_200.json  개발용 BIRD train 200문항 (dev와 DB가 겹치지 않음)
src/t2s/
  data.py  schema.py  sqlexec.py  evaluation.py  llm.py  prompts.py  pipeline.py
  modules/value_index.py  modules/schema_linking.py  modules/fewshot.py (아직 구현하지 않음)
scripts/                서버, 실행, 평가, 결과표, 틀린 문항 문서, 데모, smoke test
tests/                  CPU 테스트
results/coder7b/dev/    결과표의 실행 기록과 문항별 점수
```

## 데이터와 라이선스
- 코드는 MIT 라이선스입니다.
- [BIRD](https://bird-bench.github.io/)는 CC BY-SA 4.0으로 배포됩니다. `data/traindev_200.json`은 BIRD train의 일부라 같은 라이선스를 따릅니다. BIRD DB 파일은 넣지 않았습니다.
