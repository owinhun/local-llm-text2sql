"""결과표 만들기: 평가 요약(*.eval.json)을 모아 README에 넣을 표를 만든다.

    python scripts/make_table.py --model coder7b            # results/coder7b/dev 를 읽어 표를 출력
    python scripts/make_table.py --model coder7b --write    # README.md의 결과표도 갱신
    python scripts/make_table.py --dir results/_smoke       # 다른 폴더를 읽는다 (점검용)

각 줄은 scripts/evaluate.py 가 만든 <config>.eval.json 과 <config>.eval_items.jsonl 을 읽는다.
"앞 줄 대비"는 같은 문항끼리 비교한 EX 차이와 95% 신뢰구간(paired bootstrap)이다.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from t2s.data import PROJECT_ROOT, read_jsonl  # noqa: E402
from t2s.evaluation import load_traces, paired_bootstrap  # noqa: E402

# (줄 번호, 설명, config 이름, 비교 대상 config)
ROWS = [
    ("1", "기본: 테이블과 컬럼 이름만", "r1_names", None),
    ("2", "+ 타입과 키", "r2_ddl", "r1_names"),
    ("3", "+ 컬럼 설명과 예시값", "r3_rich", "r2_ddl"),
    ("4", "+ value grounding", "r4_value", "r3_rich"),
    ("5", "+ 실행 기반 수정 (최종 설정)", "r5_repair", "r4_value"),
    ("6", "최종 설정에서 힌트(evidence) 제거", "r6_no_evidence", "r5_repair"),
]
START, END = "<!-- result-table:start -->", "<!-- result-table:end -->"
WARN_KEYS = [("pipeline_errors", "실행 오류"), ("missing_predictions", "예측 없음"),
             ("truncated_items", "잘린 응답"), ("non_fence_items", "코드 블록 밖에서 추출"),
             ("non_fence_repairs", "수정 응답에서 코드 블록 밖 추출")]


def load(folder: Path, name: str):
    """(요약, {문항: 정답 여부}) 또는 아직 평가하지 않았으면 None."""
    summary_path, items_path = folder / f"{name}.eval.json", folder / f"{name}.eval_items.jsonl"
    if not summary_path.exists() or not items_path.exists():
        return None
    items = {r["question_id"]: r["correct"] for r in read_jsonl(items_path)}
    return json.loads(summary_path.read_text()), items


def ex_cell(summary: dict) -> str:
    o = summary["overall"]
    return f"{o['ex'] * 100:.1f} ({o['ci95'][0] * 100:.1f} ~ {o['ci95'][1] * 100:.1f})"


def delta_cell(base_items: dict, items: dict) -> str:
    ids = sorted(set(base_items) & set(items))
    if not ids:
        return ""
    c = paired_bootstrap([base_items[i] for i in ids], [items[i] for i in ids])
    return f"{c['delta'] * 100:+.1f} ({c['ci'][0] * 100:+.1f} ~ {c['ci'][1] * 100:+.1f})"


def latency_line(folder: Path) -> str | None:
    """--workers 1 로 따로 돌린 실행(<config>_lat.jsonl)에서 문항당 응답 시간을 읽는다."""
    parts = []
    for num, _, name, _ in ROWS:
        path = folder / f"{name}_lat.jsonl"
        if not path.exists():
            continue
        times = [t["latency"] for t in load_traces(str(path)).values() if not t.get("error")]
        if times:
            parts.append(f"{num}번 줄 평균 {statistics.mean(times):.1f}초 (중앙값 {statistics.median(times):.1f}초, "
                         f"{len(times)}문항)")
    return "응답 시간 (한 번에 한 문항씩 처리): " + ", ".join(parts) if parts else None


def build(folder: Path) -> str:
    loaded = {name: load(folder, name) for _, _, name, _ in ROWS}
    lines = ["| 줄 | 설정 | config | EX (95% 신뢰구간) | 앞 줄 대비 | 문항당 토큰 | LLM 호출 |",
             "|---|---|---|---|---|---|---|"]
    notes = []
    for num, desc, name, base in ROWS:
        got = loaded[name]
        if got is None:
            lines.append(f"| {num} | {desc} | `{name}` | (아직 없음) | | | |")
            continue
        summary, items = got
        delta = delta_cell(loaded[base][1], items) if base and loaded.get(base) else ""
        tokens = summary.get("avg_prompt_tokens", 0) + summary.get("avg_completion_tokens", 0)
        lines.append(f"| {num} | {desc} | `{name}` | {ex_cell(summary)} | {delta} | {tokens:,.0f} | "
                     f"{summary.get('avg_llm_calls', 0):.2f} |")
        warns = [f"{label} {summary[key]}문항" for key, label in WARN_KEYS if summary.get(key)]
        if warns:
            notes.append(f"- [주의] {num}번 줄: " + ", ".join(warns))

    done = [got for got in loaded.values() if got]
    if done:
        cfg_path = next((folder / f"{name}.config.yaml" for _, _, name, _ in ROWS
                         if (folder / f"{name}.config.yaml").exists()), None)
        model = (yaml.safe_load(cfg_path.read_text()).get("llm") or {}).get("model", "?") if cfg_path else "?"
        sizes = sorted({got[0]["overall"]["n"] for got in done})
        notes.insert(0, f"- 모델 `{model}`, 문항 수 {', '.join(str(n) for n in sizes)}. "
                        "EX는 실행 결과가 정답과 같은 문항의 비율(%)이다.")
    rep = load(folder, "r1_names_rep2")
    if rep and loaded["r1_names"]:
        a, b = loaded["r1_names"][0]["overall"]["ex"] * 100, rep[0]["overall"]["ex"] * 100
        notes.append(f"- 1번 줄을 한 번 더 돌린 결과: {a:.1f} / {b:.1f} (차이 {abs(a - b):.1f}점). "
                     "실행마다 이 정도는 흔들린다.")
    lat = latency_line(folder)
    if lat:
        notes.append(f"- {lat}")
    return "\n".join(lines + [""] + notes).rstrip() + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="coder7b")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--dir", default=None, help="결과 폴더 (기본: results/<model>/<split>)")
    ap.add_argument("--write", action="store_true", help="README.md의 결과표(표시 사이)를 갱신한다")
    args = ap.parse_args()

    folder = Path(args.dir) if args.dir else PROJECT_ROOT / "results" / args.model / args.split
    table = build(folder)
    print(table, end="")
    if args.write:
        readme = PROJECT_ROOT / "README.md"
        text = readme.read_text()
        if text.count(START) != 1 or text.count(END) != 1:
            sys.exit(f"[table] README.md에 표를 넣을 자리({START} ... {END})가 없습니다")
        head, rest = text.split(START)
        readme.write_text(f"{head}{START}\n{table}{END}{rest.split(END)[1]}")
        print(f"[table] {readme} 의 결과표를 갱신했습니다")


if __name__ == "__main__":
    main()
