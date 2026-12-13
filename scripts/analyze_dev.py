"""GPU 없이 하는 dev 데이터 분석.

1) DB별 전체 스키마 프롬프트 길이 (Qwen 토크나이저 기준)
2) 정답 SQL이 사용하는 테이블/컬럼 수 (schema linking이 얼마나 줄일 수 있는지)
3) value retrieval recall: 정답 SQL의 문자열 리터럴을 질문(+evidence)으로 찾아내는 비율

    python scripts/analyze_dev.py --split dev --out reports/dev_analysis.md
"""
from __future__ import annotations

import argparse
import statistics as st
import sys
import time
from collections import defaultdict
from pathlib import Path

import sqlglot
from sqlglot import exp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from t2s.data import load_paths, load_split  # noqa: E402
from t2s.modules import schema_linking as sl  # noqa: E402
from t2s.modules.value_index import load_index  # noqa: E402
from t2s.schema import load_schema, render_schema  # noqa: E402


def string_literals(sql: str) -> list[str]:
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:  # noqa: BLE001
        return []
    return [l.this for l in tree.find_all(exp.Literal) if l.is_string and l.this.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--out", default="reports/dev_analysis.md")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    ntok = lambda s: len(tok(s).input_ids)  # noqa: E731

    paths = load_paths()
    exs = load_split(args.split, paths)
    lines = [f"# {args.split} 데이터 분석 (GPU 불필요)\n", f"- 문항 수: {len(exs)}\n"]

    # 1) 스키마 길이
    lines.append("\n## 1. DB별 전체 스키마 프롬프트 길이 (토큰)\n")
    lines.append("| DB | 테이블 | 컬럼 | 기본(설명+예시값) | 설명 없음 | 예시값 없음 | 이름과 타입만 |")
    lines.append("|---|---|---|---|---|---|---|")
    full_len = {}
    for db_path in sorted({e.db_path for e in exs}):
        s = load_schema(db_path)
        ncol = sum(len(t.columns) for t in s.tables)
        a = ntok(render_schema(s))
        b = ntok(render_schema(s, with_desc=False))
        c = ntok(render_schema(s, with_samples=False))
        d = ntok(render_schema(s, with_desc=False, with_samples=False))
        full_len[s.db_id] = a
        lines.append(f"| {s.db_id} | {len(s.tables)} | {ncol} | {a:,} | {b:,} | {c:,} | {d:,} |")

    # 2) 정답 스키마 크기
    tcount, ccount, total_cols, oracle_len, fail = [], [], [], [], 0
    for e in exs:
        s = load_schema(e.db_path)
        g = sl.gold_schema_items(e.gold_sql, s)
        if not g:
            fail += 1
            continue
        tcount.append(len(g))
        ccount.append(sum(len(v) for v in g.values()))
        total_cols.append(sum(len(t.columns) for t in s.tables))
        oracle_len.append(ntok(render_schema(s, keep=g)))
    lines.append("\n## 2. 정답 SQL이 실제로 쓰는 스키마\n")
    lines.append(f"- 파싱 실패: {fail}문항")
    lines.append(f"- 테이블 수: 평균 {st.mean(tcount):.2f}, 최대 {max(tcount)}")
    lines.append(f"- 컬럼 수: 평균 {st.mean(ccount):.2f}, 최대 {max(ccount)} "
                 f"(DB 전체 컬럼 평균 {st.mean(total_cols):.1f}개 중)")
    full_avg = st.mean(full_len[e.db_id] for e in exs)
    lines.append(f"- 스키마 프롬프트 토큰: 전체 스키마 평균 {full_avg:,.0f} → 정답 스키마만 평균 "
                 f"{st.mean(oracle_len):,.0f} ({st.mean(oracle_len) / full_avg * 100:.1f}%)")

    # 3) value retrieval recall
    idx_dir = paths["value_index_dir"]
    stats = defaultdict(lambda: [0, 0, 0])  # [literal 수, 인덱스에 존재, 검색 성공]
    per_q_ms = []
    n_hits = []
    for e in exs:
        lits = string_literals(e.gold_sql)
        if not lits:
            continue
        idx = load_index(idx_dir, e.db_id)
        all_vals = {v for _, _, v in idx.values}
        for use_ev in (False, True):
            text = e.question + (" " + e.evidence if use_ev else "")
            t0 = time.time()
            hits = idx.search(text)
            if use_ev:
                per_q_ms.append((time.time() - t0) * 1000)
                n_hits.append(len(hits))
            found = {v for _, _, v, _ in hits}
            for lit in lits:
                key = "with_evidence" if use_ev else "question_only"
                stats[key][0] += 1
                if lit in all_vals:
                    stats[key][1] += 1
                    stats[key][2] += lit in found
    lines.append("\n## 3. Value retrieval (현재 구현 기준)\n")
    lines.append("정답 SQL의 문자열 리터럴 중, 인덱스에 실제로 존재하는 값을 검색으로 찾은 비율\n")
    lines.append("| 입력 | 리터럴 수 | 인덱스에 존재 | 검색 성공 | recall |")
    lines.append("|---|---|---|---|---|")
    for k, (n, inidx, hit) in stats.items():
        lines.append(f"| {k} | {n} | {inidx} | {hit} | {hit / max(inidx, 1) * 100:.1f}% |")
    lines.append(f"\n- 검색 시간: 문항당 평균 {st.mean(per_q_ms):.1f}ms, 최대 {max(per_q_ms):.0f}ms")
    lines.append(f"- 반환 값 수: 평균 {st.mean(n_hits):.1f}개")
    lines.append("- 인덱스에 없는 리터럴은 LIKE 패턴('%abc%'), 날짜, 숫자형 문자열 등")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
