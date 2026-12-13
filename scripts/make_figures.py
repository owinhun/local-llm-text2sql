"""README용 그림: 결과표 여섯 줄의 실행 정확도 (figures/ablation.png).

    python scripts/make_figures.py          # matplotlib 필요
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "coder7b" / "dev"
OUT = ROOT / "figures"

ROWS = [
    ("r1_names", "Names\nonly"),
    ("r2_ddl", "+ types\n& keys"),
    ("r3_rich", "+ descriptions\n& samples"),
    ("r4_value", "+ value\ngrounding"),
    ("r5_repair", "+ execution\nrepair"),
    ("r6_no_evidence", "Final,\nno hints"),
]
BLUE, ORANGE = "#257de0", "#f47230"     # 범주 색 1, 2번 (색각 이상 검증된 기본 팔레트)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def main() -> None:
    ex, lo, hi = [], [], []
    for key, _ in ROWS:
        o = json.loads((RES / f"{key}.eval.json").read_text())["overall"]
        ex.append(o["ex"] * 100)
        lo.append(o["ex"] * 100 - o["ci95"][0] * 100)
        hi.append(o["ci95"][1] * 100 - o["ex"] * 100)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
    x = [0, 1, 2, 3, 4, 5.4]                       # 6번 줄은 조건이 달라서 조금 떼어 놓는다
    colors = [BLUE] * 5 + [ORANGE]
    ax.bar(x, ex, width=0.62, color=colors, zorder=2)
    ax.errorbar(x, ex, yerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=1, capsize=3, zorder=3)
    for xi, v, h in zip(x, ex, hi):
        ax.text(xi, v + h + 1.2, f"{v:.1f}", ha="center", va="bottom", color=INK, fontsize=10, fontweight="bold")
    for i in range(1, 5):
        d = ex[i] - ex[i - 1]
        ax.text(x[i], 3, f"{d:+.1f}", ha="center", va="bottom", color="white", fontsize=9)

    ax.set_xticks(x, [label for _, label in ROWS], color=INK, fontsize=9)
    ax.set_ylim(0, 70)
    ax.set_ylabel("Execution accuracy (%)", color=INK2)
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(axis="y", colors=INK2, length=0)
    ax.tick_params(axis="x", length=0)
    ax.set_title("BIRD dev (1,534 questions), Qwen2.5-Coder-7B: each step adds one stage",
                 loc="left", color=INK, fontsize=11, pad=12)
    fig.text(0.01, 0.01, "Error bars: 95% bootstrap CI. White numbers: gain over the previous step. "
             "Orange: same pipeline without BIRD's per-question hints.", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "ablation.png", facecolor="white")
    print(OUT / "ablation.png")


if __name__ == "__main__":
    main()
