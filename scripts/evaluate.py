"""예측 jsonl을 평가한다.

예시:
    python scripts/evaluate.py results/coder7b/dev/r1_names.jsonl --split dev
    python scripts/evaluate.py A.jsonl --split dev --compare B.jsonl   # paired bootstrap

출력: 같은 위치에 *.eval.json (요약) 과 *.eval_items.jsonl (문항별 결과)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from t2s.data import load_split  # noqa: E402
from t2s.evaluation import corrupted_outputs, evaluate, load_preds, load_traces, paired_bootstrap, summarize  # noqa: E402


def run_eval(pred_path, examples, timeout, workers):
    preds = load_preds(pred_path)
    missing = sum(1 for e in examples if e.question_id not in preds)
    results = evaluate(examples, preds, timeout=timeout, workers=workers)
    return results, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--compare", default=None, help="비교할 다른 예측 파일 (pred 대비 개선량 계산)")
    args = ap.parse_args()

    examples = load_split(args.split, limit=args.limit)
    results, missing = run_eval(args.pred, examples, args.timeout, args.workers)
    summary = summarize(results)
    summary["missing_predictions"] = missing

    # 실행 기록의 비용 정보도 같이 요약한다. 평가한 문항만, 문항마다 기록 하나씩만 센다
    # (오류 후 재시도한 문항은 줄이 여러 개라서 줄 수로 나누면 평균이 틀어진다).
    by_q = load_traces(args.pred)
    traces = [by_q[e.question_id] for e in examples if e.question_id in by_q]
    summary["pipeline_errors"] = sum(1 for t in traces if t.get("error"))
    ok = [t for t in traces if not t.get("error")]
    if ok:
        n = len(ok)
        # latency는 여러 문항을 동시에 처리하는 중에 한 문항이 끝나기까지 걸린 시간이다 (대기 포함).
        # 한 사람이 질문 하나를 보냈을 때의 응답 시간은 --workers 1로 따로 재야 한다.
        summary["avg_latency_s"] = sum(t.get("latency", 0) for t in ok) / n
        summary["avg_llm_time_s"] = sum(t.get("llm_time", 0) for t in ok) / n
        summary["avg_llm_calls"] = sum(t.get("llm_calls", 0) for t in ok) / n
        summary["avg_prompt_tokens"] = sum(t.get("prompt_tokens", 0) for t in ok) / n
        summary["avg_completion_tokens"] = sum(t.get("completion_tokens", 0) for t in ok) / n
    # 아래 값들이 크면 점수가 모델 능력이 아니라 실험 장치 문제를 반영한 것일 수 있다
    summary["truncated_items"] = sum(1 for t in traces if t.get("truncated"))
    summary["non_fence_items"] = sum(
        1 for t in traces if any(m != "fence" for m in t.get("extract_modes", [])))
    # 서빙 쪽 문제로 깨진 응답. 한 DB에 몰려 있으면 그 DB의 점수가 통째로 무너진다 (처음 실행에서 겪었다)
    db_of = {e.question_id: e.db_id for e in examples}
    bad = [t for t in traces if corrupted_outputs(t)]
    summary["corrupted_items"] = len(bad)
    by_db: dict[str, int] = {}
    for t in bad:
        by_db[db_of[t["question_id"]]] = by_db.get(db_of[t["question_id"]], 0) + 1
    summary["corrupted_by_db"] = dict(sorted(by_db.items(), key=lambda kv: -kv[1]))
    summary["non_fence_repairs"] = sum(
        1 for t in traces if any(r.get("mode", "fence") != "fence" for r in t.get("repairs", [])))

    if args.compare:
        other, _ = run_eval(args.compare, examples, args.timeout, args.workers)
        a = {r["question_id"]: r["correct"] for r in results}
        b = {r["question_id"]: r["correct"] for r in other}
        ids = sorted(set(a) & set(b))
        summary["compare"] = {"against": args.compare,
                              **paired_bootstrap([a[i] for i in ids], [b[i] for i in ids])}

    base = Path(args.pred).with_suffix("")
    Path(f"{base}.eval.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    with open(f"{base}.eval_items.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    o = summary["overall"]
    print(f"EX = {o['ex']*100:.2f}  (95% CI {o['ci95'][0]*100:.2f}~{o['ci95'][1]*100:.2f}, n={o['n']})")
    for k, v in summary["by_difficulty"].items():
        print(f"  {k:12s} {v['ex']*100:6.2f}  (n={v['n']})")
    print(f"  exec success rate: {summary['pred_exec_success_rate']*100:.2f}")
    if summary["pipeline_errors"] or summary["missing_predictions"]:
        print(f"  [주의] 실행 오류 {summary['pipeline_errors']}문항, 예측 없음 {summary['missing_predictions']}문항. "
              "모두 오답으로 계산되었습니다. run.py를 같은 명령으로 다시 실행해 채운 뒤 평가하세요.")
    if summary["truncated_items"] or summary["non_fence_items"] or summary["non_fence_repairs"]:
        print(f"  [주의] 잘린 응답 {summary['truncated_items']}문항, "
              f"정상 코드 블록이 아닌 곳에서 추출 {summary['non_fence_items']}문항 "
              f"(수정 단계 응답에서는 {summary['non_fence_repairs']}문항)")
    if summary["corrupted_items"]:
        top = ", ".join(f"{k} {v}" for k, v in list(summary["corrupted_by_db"].items())[:3])
        print(f"  [주의] 깨진 응답(SELECTSELECT, 빈 코드 블록 등) {summary['corrupted_items']}문항 ({top}). "
              "모델이 아니라 서빙 문제일 수 있다. 0이 아니면 결과표에 쓰기 전에 원인을 본다 (README의 \"결과표를 읽을 때 주의할 것\")")
    if "compare" in summary:
        c = summary["compare"]
        print(f"  compare: delta={c['delta']*100:+.2f}p  CI({c['ci'][0]*100:+.2f}, {c['ci'][1]*100:+.2f})"
              f"  P(better)={c['p_better']:.3f}")


if __name__ == "__main__":
    main()
