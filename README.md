# Local LLM Text-to-SQL

**English** | [한국어](README.ko.md)

A Text-to-SQL pipeline that turns a natural-language question into SQLite and runs it, using a **local open-source LLM** (Qwen2.5-Coder-7B-Instruct served with vLLM).
Each pipeline stage can be switched on or off by config, and the effect of every stage is measured on the **full BIRD dev set (1,534 questions)**.

## Results

Execution accuracy (EX) on BIRD dev, Qwen2.5-Coder-7B-Instruct, greedy decoding. Each row adds one stage to the row above.

| # | Setting | EX (95% CI) | vs. previous row | Tokens / question | LLM calls |
|---|---|---|---|---|---|
| 1 | Table and column names only | 45.0 (42.6 ~ 47.5) | | 444 | 1.00 |
| 2 | + types and keys (CREATE TABLE) | 51.2 (48.9 ~ 53.6) | +6.3 (+4.6 ~ +8.0) | 765 | 1.00 |
| 3 | + column descriptions and sample values | 54.1 (51.6 ~ 56.6) | +2.9 (+1.0 ~ +4.6) | 3,763 | 1.00 |
| 4 | + value grounding | 55.9 (53.5 ~ 58.3) | +1.8 (+0.8 ~ +2.9) | 3,790 | 1.00 |
| 5 | + execution-guided repair (**final**) | **58.3** (55.9 ~ 60.6) | +2.3 (+1.5 ~ +3.2) | 4,778 | 1.25 |
| 6 | Final setting without BIRD hints (evidence) | **49.4** (46.9 ~ 52.0) | -8.9 (-10.9 ~ -7.0) vs. row 5 | 4,915 | 1.28 |

- **Every stage helped**, and every paired 95% CI is above zero. The largest gain came from giving the model a proper schema (types and keys, +6.3).
- **Execution-guided repair** fixed 43 questions that row 4 got wrong and broke 7 that row 4 got right.
- **Rows 5 and 6 differ in conditions, not just numbers.** BIRD provides a hand-written hint for each question. Real users don't, so the no-hint score (49.4) is the more realistic one.
- **Sanity check against a published number:** row 1 (45.0) is within a few points of the 42.6 reported for the same model under a similar setting ([arXiv:2606.29733](https://arxiv.org/abs/2606.29733), Table 2). The prompts are not identical, so this confirms the setup is sane rather than reproducing the paper.
- **Run-to-run variation:** running row 1 twice gave 45.0 and 45.0.
- **Latency** (one question at a time): row 1 0.7 s, row 5 1.9 s on average (median 1.0 s).

CIs are bootstrap over questions; "vs. previous row" is a paired comparison on the same questions. Run logs and per-question results are in `results/coder7b/dev/`.

## Pipeline

```text
question (+ hint)
  → schema text: names only / CREATE TABLE / + column descriptions and sample values
  → value grounding: find DB values that match phrases in the question and show them next to their columns
  → LLM generates SQL
  → run read-only; on an error or empty result, show it to the model and regenerate (up to 2 times)
  → the attempt with the best execution outcome becomes the final SQL
```

| Stage | Where | Notes |
|---|---|---|
| Schema representation | `src/t2s/schema.py` | Reads the SQLite schema; names-only or CREATE TABLE with types and keys; optional column descriptions and sample values from BIRD's description files |
| Value grounding | `src/t2s/modules/value_index.py` | Token inverted index over DB text values plus fuzzy matching (rapidfuzz); matched values are written into the prompt |
| Generation | `src/t2s/llm.py`, `prompts.py` | OpenAI-compatible client for vLLM; robust SQL extraction from the response |
| Execution and repair | `src/t2s/sqlexec.py`, `pipeline.py` | Read-only execution in separate processes with timeouts; error/empty-result feedback loop |
| Evaluation | `src/t2s/evaluation.py` | BIRD-style execution match (result-set comparison), bootstrap CIs, paired comparison between configs |

Each row of the table is a config file in `configs/exp/` (`r1_names.yaml` … `r6_no_evidence.yaml`).

## Keeping the numbers honest
- **BIRD dev was used only for the final runs.** All prompt and code changes were checked on a separate 200-question set drawn from BIRD train (`data/traindev_200.json`), whose databases do not overlap with dev.
- **The evaluation flags setup problems instead of hiding them.** Every summary reports truncated responses, SQL extracted from outside a code block, failed runs, missing predictions, and corrupted responses. A non-zero count means the score may reflect the setup rather than the model.
- **The pipeline is tested without a GPU.** Unit tests cover schema rendering, SQL extraction, execution, evaluation and the repair loop. A smoke test runs every config end to end against a fake LLM server, including one that answers in deliberately messy formats.

### A serving bug that distorted the first results
The first full run looked plausible overall, but some rows behaved strangely. Column descriptions seemed to hurt (-0.5), and repair seemed to add +7.9.

Looking at the raw responses showed that, despite greedy decoding, some outputs were corrupted: `SELECTSELECT`, `FROM FROM`, a lone `` ```sql ``. These were concentrated in one or two databases per run, and one database dropped from 84.5 to 22.5 between rows.

- The server had prefix caching on, processed 32 requests concurrently, and its KV cache (66,800 tokens) was full during the long-prompt rows.
- Requests sent one at a time had no corrupted responses.
- With prefix caching off and a larger KV cache, a diagnostic run had zero corrupted responses, and the agreement between two identical runs rose from 79.3% to 93.1%.
- All six rows were then re-run under that setting. Between 40 and 133 questions per row changed outcome, almost all from wrong to right.

The evaluator now counts corrupted responses automatically (`looks_corrupted` in `src/t2s/evaluation.py`), `scripts/serve_vllm.sh` takes `PREFIX_CACHING=0`, and `scripts/run_table.sh diag` repeats the diagnostic. The table above has no corrupted responses.

## Limitations
- **One model, one run per row.** No comparison across model families or sizes.
- **Hints matter a lot.** The headline 58.3 uses BIRD's per-question hints; without them it is 49.4.
- **The schema is long.** With descriptions and sample values, prompts are about 3,800 tokens per question; no schema pruning is used (a schema-linking option exists in `configs/exp/opt_schema_link.yaml` but is not part of the table).
- **BIRD's labels are not perfect.** Some "wrong" answers are arguably correct, which is not adjusted for.


## Reproduce

Requirements: Python 3.10+. A GPU (~24 GB free for the 7B model) is needed only for the LLM server; everything else runs on CPU.

```bash
pip install -e .
pip install pytest vllm==0.8.5 fastapi uvicorn jinja2    # tests, server, demo

pytest -q                                # tests that need BIRD data are skipped until it is downloaded
bash scripts/smoke_test.sh               # every config end to end against a fake LLM server

# BIRD data (https://bird-bench.github.io/): put dev and train under data/bird/ (see configs/paths.yaml)
python scripts/build_value_index.py --split dev

PREFIX_CACHING=0 MEM_GB=60 GPUS=0 bash scripts/serve_vllm.sh coder7b   # vLLM server, port 8471
bash scripts/run_table.sh check          # 50 traindev questions with the real model
bash scripts/run_table.sh r1             # row 1 on full dev, compared with the published number
bash scripts/run_table.sh rest           # rows 2-6 and a repeat of row 1
bash scripts/run_table.sh latency
bash scripts/run_table.sh table          # builds the results table

python scripts/demo_app.py --model coder7b   # demo UI (Korean): question → SQL → result, with intermediate steps
```

Machine-specific settings (virtualenv, local model folders, data location) go in `configs/local.env` and `configs/paths.local.yaml`, which are git-ignored; see `configs/local.env.example`.

## Repository layout

```text
configs/
  paths.yaml            data locations
  models/               LLM server settings
  exp/                  one config per results-table row (r1-r6) and optional settings (opt_*)
data/traindev_200.json  200 BIRD train questions for development (no DB overlap with dev)
src/t2s/
  data.py  schema.py  sqlexec.py  evaluation.py  llm.py  prompts.py  pipeline.py
  modules/value_index.py  modules/schema_linking.py  modules/fewshot.py (not implemented yet)
scripts/                server, runs, evaluation, results table, failure sheet, demo, smoke test
tests/                  CPU-only tests
results/coder7b/dev/    run logs and per-question scores for the table
```

## Data and license
- The code is under the MIT License.
- [BIRD](https://bird-bench.github.io/) is distributed under CC BY-SA 4.0. `data/traindev_200.json` is a subset of BIRD train and keeps that license. The BIRD databases are not included.
