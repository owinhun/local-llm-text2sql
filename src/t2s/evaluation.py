"""Execution Accuracy 평가.

BIRD 공식 평가와 같은 기준: 예측 SQL과 정답 SQL의 실행 결과를 set으로 비교한다
(행 순서와 중복은 무시).
"""
from __future__ import annotations

import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .data import Example, read_jsonl
from .sqlexec import execute


def ex_match(pred_rows, gold_rows) -> bool:
    return set(pred_rows) == set(gold_rows)


def _eval_one(args) -> dict:
    qid, db_path, pred_sql, gold_sql, timeout = args
    gold = execute(db_path, gold_sql, timeout=timeout)
    if not pred_sql or not pred_sql.strip():
        return {"question_id": qid, "correct": 0, "pred_ok": False, "pred_error": "empty prediction",
                "gold_ok": gold.ok}
    pred = execute(db_path, pred_sql, timeout=timeout)
    correct = int(pred.ok and gold.ok and ex_match(pred.rows, gold.rows))
    return {
        "question_id": qid,
        "correct": correct,
        "pred_ok": pred.ok,
        "pred_error": pred.error,
        "pred_empty": pred.empty,
        "gold_ok": gold.ok,
        "gold_error": gold.error,
    }


def evaluate(examples: list[Example], preds: dict[int, str], timeout: float = 30.0,
             workers: int = 16) -> list[dict]:
    jobs = [(ex.question_id, ex.db_path, preds.get(ex.question_id, ""), ex.gold_sql, timeout)
            for ex in examples]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_eval_one, jobs, chunksize=4))
    by_id = {ex.question_id: ex for ex in examples}
    for r in results:
        r["difficulty"] = by_id[r["question_id"]].difficulty
        r["db_id"] = by_id[r["question_id"]].db_id
    return results


def bootstrap_ci(values, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap(a: list[int], b: list[int], n_boot: int = 2000, seed: int = 0) -> dict:
    """같은 문항 집합에서 두 시스템의 차이(b - a)와 신뢰구간, b가 a보다 나은 비율."""
    a_arr, b_arr = np.asarray(a, float), np.asarray(b, float)
    diff = b_arr - a_arr
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boots = diff[idx].mean(axis=1)
    return {"delta": float(diff.mean()), "ci": (float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))),
            "p_better": float((boots > 0).mean())}


def summarize(results: list[dict]) -> dict:
    def stat(rs):
        vals = [r["correct"] for r in rs]
        lo, hi = bootstrap_ci(vals)
        return {"n": len(vals), "ex": float(np.mean(vals)) if vals else float("nan"), "ci95": [lo, hi]}

    groups = defaultdict(list)
    for r in results:
        groups[r["difficulty"]].append(r)
    by_db = defaultdict(list)
    for r in results:
        by_db[r["db_id"]].append(r)
    return {
        "overall": stat(results),
        "by_difficulty": {k: stat(v) for k, v in sorted(groups.items())},
        "by_db": {k: stat(v) for k, v in sorted(by_db.items())},
        "pred_exec_success_rate": float(np.mean([r["pred_ok"] for r in results])) if results else float("nan"),
        "gold_exec_fail": sum(1 for r in results if not r.get("gold_ok", True)),
    }


# 서빙 쪽 문제로 깨진 응답의 흔적 (처음 실행에서 본 모양들). 정상 SQL에는 나오지 않는 것만 고른다.
#   SELECTSELECT, ```sqlsql : 같은 키워드가 붙어서 두 번
#   WHERE WHERE, FROM FROM   : 같은 키워드가 띄어서 두 번
#   ```sqlEGIN               : 코드 블록 표시 바로 뒤에 글자가 붙음 (```sqlite 는 정상)
#   ```sql 만 쓰고 끝남, 빈 코드 블록 : 코드 블록 표시를 빼면 아무것도 남지 않음
_CORRUPT_RE = re.compile(
    r"(SELECT|FROM|WHERE|JOIN|sql)\1"
    r"|\b(SELECT|FROM|WHERE|JOIN|GROUP BY|ORDER BY) \2\b"
    r"|```sql(?!ite)[A-Za-z]"
)
_FENCE_RE = re.compile(r"```(?:sqlite|sql)?")


def looks_corrupted(text: str) -> bool:
    """생성 응답 원문이 깨진 모양인지. 모델이 틀린 SQL을 쓴 것과는 다르다 (그건 정상 응답이다)."""
    if not _FENCE_RE.sub("", text).strip():
        return True
    return _CORRUPT_RE.search(text) is not None


def corrupted_outputs(trace: dict) -> int:
    """한 문항의 모든 생성 응답(첫 생성, 후보, 수정 단계) 중 깨진 것의 수."""
    texts = list(trace.get("raw_outputs") or []) + [r.get("raw") for r in trace.get("repairs") or []]
    return sum(1 for t in texts if t is not None and looks_corrupted(t))


def load_traces(path: str) -> dict[int, dict]:
    """결과 파일에서 문항별 기록 하나씩을 고른다.

    오류가 났던 문항은 재개할 때 다시 시도되어 줄이 여러 개 생긴다. 그중 오류가 아닌 마지막 줄을 쓰고,
    전부 오류면 마지막 줄을 쓴다.
    """
    by_q: dict[int, dict] = {}
    for r in read_jsonl(path):
        qid = r["question_id"]
        if qid not in by_q or not r.get("error") or by_q[qid].get("error"):
            by_q[qid] = r
    return by_q


def load_preds(path: str) -> dict[int, str]:
    return {qid: r.get("pred_sql", "") for qid, r in load_traces(path).items()}
