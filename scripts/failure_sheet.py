"""틀린 문항 시트 만들기 (실패 유형 정리용).

    python scripts/evaluate.py results/coder7b/dev/r5_repair.jsonl --split dev      # 먼저 평가
    python scripts/failure_sheet.py results/coder7b/dev/r5_repair.jsonl --split dev --n 50

틀린 문항 중 n개를 고정된 방식으로 뽑아서 질문, 정답 SQL, 예측 SQL, 두 실행 결과를 나란히 적은 문서를
reports/failures_<config>.md 로 만든다. 유형은 사람이 직접 읽고 적는다.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from t2s.data import PROJECT_ROOT, load_split, read_jsonl  # noqa: E402
from t2s.evaluation import load_traces  # noqa: E402
from t2s.llm import extract_sql_with_mode  # noqa: E402
from t2s.sqlexec import ExecResult, execute  # noqa: E402

HEADER = """# 틀린 문항 {n}개 ({name}, {split})

- 전체 {total}문항 중 틀린 문항 {wrong}개에서 {n}개를 뽑았다 (seed {seed}).
- 문항마다 맨 아래 **유형**과 **메모**를 직접 채운다. 다 본 뒤에 비슷한 것끼리 묶어 유형 3~5개로 정리한다.
- 유형은 보면서 직접 정한다. 흔히 나오는 예: 다른 컬럼이나 테이블을 고름, 조인 누락, 값 표기가 DB와 다름,
  집계나 그룹 기준이 다름, 질문을 다르게 해석함, 정답 쪽이 의심스러움.
- 이 문서를 본 뒤에는 그 내용으로 프롬프트나 코드를 고쳐서 dev 점수를 다시 내지 않는다 (plan_v3.md 2.6절).
"""


def preview(res: ExecResult, limit: int = 5, width: int = 300) -> str:
    """실행 결과를 몇 줄로 요약한다."""
    if not res.ok:
        return f"실행 실패: {res.error}"
    if not res.rows:
        return "빈 결과 (0행)"
    head = f"{len(res.rows)}행 × {len(res.rows[0])}열"
    if res.columns:
        head += " | 컬럼: " + ", ".join(str(c) for c in res.columns)[:width]
    body = "\n".join(str(r)[:width] for r in res.rows[:limit])
    more = f"\n... (나머지 {len(res.rows) - limit}행 생략)" if len(res.rows) > limit else ""
    return f"{head}\n{body}{more}"


def fence(text: str, lang: str = "") -> str:
    return f"```{lang}\n{text}\n```"


def indent(text: str) -> str:
    return "\n".join("  " + line for line in text.splitlines())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    base = Path(args.pred).with_suffix("")
    items_path = Path(f"{base}.eval_items.jsonl")
    if not items_path.exists():
        sys.exit(f"[sheet] {items_path} 가 없습니다. scripts/evaluate.py 를 먼저 실행하세요.")
    items = read_jsonl(items_path)
    wrong = sorted(r["question_id"] for r in items if not r["correct"])
    if not wrong:
        sys.exit("[sheet] 틀린 문항이 없습니다.")
    picked = sorted(random.Random(args.seed).sample(wrong, min(args.n, len(wrong))))
    examples = {e.question_id: e for e in load_split(args.split)}
    traces = load_traces(args.pred)

    out = [HEADER.format(n=len(picked), name=base.name, split=args.split, total=len(items),
                         wrong=len(wrong), seed=args.seed)]
    for k, qid in enumerate(picked, 1):
        e, t = examples[qid], traces.get(qid, {})
        pred_sql = t.get("pred_sql", "")
        out.append(f"\n---\n\n## {k}. 문항 {qid} · {e.db_id} · {e.difficulty}\n")
        out.append(f"**질문:** {e.question}\n")
        if e.evidence:
            out.append(f"**힌트:** {e.evidence}\n")
        out.append("**정답 SQL**\n" + fence(e.gold_sql, "sql"))
        out.append(fence(preview(execute(e.db_path, e.gold_sql, timeout=args.timeout))) + "\n")
        repairs = t.get("repairs", [])
        out.append(f"**예측 SQL** (LLM 호출 {t.get('llm_calls', 0)}회, 수정 요청 {len(repairs)}회)\n"
                   + fence(pred_sql or "(예측 없음)", "sql"))
        if t.get("error"):
            out.append(f"파이프라인 오류: {t['error']}\n")
        elif pred_sql:
            out.append(fence(preview(execute(e.db_path, pred_sql, timeout=args.timeout))) + "\n")
        if repairs:  # 처음 생성한 SQL과, 실행 결과를 보고 고친 과정
            raw = (t.get("raw_outputs") or [""])[0]
            out.append("수정 과정:\n")
            if raw:
                out.append("- 처음 생성한 SQL:\n\n" + indent(fence(extract_sql_with_mode(raw)[0], "sql")))
            for i, r in enumerate(repairs, 1):
                out.append(f"- 수정 {i}. 피드백: {r.get('feedback', '')}\n\n" + indent(fence(r.get("sql", ""), "sql")))
            out.append("")
        out.append("**유형:** \n\n**메모:** \n")

    out_path = Path(args.out) if args.out else PROJECT_ROOT / "reports" / f"failures_{base.name}.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out))
    print(f"[sheet] 틀린 문항 {len(wrong)}개 중 {len(picked)}개를 {out_path} 에 썼습니다")


if __name__ == "__main__":
    main()
