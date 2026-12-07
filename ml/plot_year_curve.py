# plot_year_curve.py — 활동 연도 점수 곡선(지수 vs 가우스)을 척도별로 그려 비교한다.
# 실행: python plot_year_curve.py  → ml/year_curve.png 저장
import math
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # 창 없이 파일로만 저장
import matplotlib.pyplot as plt

from load_data import load_figures
from similarity import mid_year

plt.rcParams["font.family"] = "Malgun Gothic"  # 한글 글꼴(Windows)
plt.rcParams["axes.unicode_minus"] = False

SCALES = [50, 100, 200]
REF_PAIRS = [("세종대왕", "세조"), ("광개토대왕", "진흥왕")]  # 기준으로 보는 쌍


def exp_curve(d, s):
    return math.exp(-d / s)


def gauss_curve(d, s):
    return math.exp(-(d / s) ** 2)


def main():
    figures = load_figures()
    by_name = {f["name"]: f for f in figures}
    diffs = [abs(mid_year(a) - mid_year(b)) for a, b in combinations(figures, 2)]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 9), height_ratios=[3, 2])
    xs = list(range(0, 501, 5))
    colors = {50: "tab:blue", 100: "tab:orange", 200: "tab:green"}
    for s in SCALES:
        ax1.plot(xs, [exp_curve(x, s) for x in xs], color=colors[s], label=f"지수 척도 {s}")
        ax1.plot(xs, [gauss_curve(x, s) for x in xs], color=colors[s], ls="--", label=f"가우스 척도 {s}")

    for a, b in REF_PAIRS:
        if a in by_name and b in by_name:
            d = abs(mid_year(by_name[a]) - mid_year(by_name[b]))
            ax1.axvline(d, color="gray", lw=0.8)
            ax1.text(d + 3, 1.02, f"{a}–{b}\n{d:.0f}년", fontsize=8)
            print(f"{a}–{b}: {d:.0f}년")

    ax1.set_xlabel("가운데 해 차이(년)")
    ax1.set_ylabel("연도 점수")
    ax1.set_ylim(0, 1.12)
    ax1.legend(fontsize=8, ncol=2)
    ax1.grid(alpha=0.3)

    ax2.hist(diffs, bins=range(0, int(max(diffs)) + 50, 50), color="gray")
    ax2.set_xlabel("가운데 해 차이(년) — 전체 인물 쌍 분포 (50년 단위)")
    ax2.set_ylabel("쌍 수")
    near = [d for d in diffs if d <= 500]
    ax2.set_xlim(0, 3000)
    print(f"전체 쌍 {len(diffs)}개, 500년 이내 {len(near)}개, 100년 이내 {sum(d <= 100 for d in diffs)}개")

    out = Path(__file__).resolve().parent / "year_curve.png"
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print("저장:", out)


if __name__ == "__main__":
    main()
