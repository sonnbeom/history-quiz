# combine.py — 6단계: 속성 점수와 글 점수를 합쳐 최종 인물 수×인물 수 점수표를 만든다.
# 최종 = 속성 0.8 + 글 0.2 → 나올 수 있는 최댓값(1.08)이 99점이 되게 바꾼다. 정답 자신은 100점.
# 절대평가: 모든 정답에 같은 기준을 쓴다. 정답과 입력을 바꿔도 점수가 같다.
# 사용법: python combine.py            → scores.json 저장
#         python combine.py 고종 [개수] → 순위 출력
import json
import sys
from pathlib import Path
import numpy as np
from load_data import load_figures
from choose_text import tables
from graph import score_with_bonus, search_names, LINK_BONUS

TEXT_SHARE = 0.2                                             # 글 비율(2026-12-29 결정)
MAX_RAW = (1 - TEXT_SHARE) * (1 + LINK_BONUS) + TEXT_SHARE   # 최댓값: 0.8×1.1 + 0.2×1 = 1.08
OUT = Path(__file__).parent / "scores.json"


def attribute_scores(figs, ids):
    """속성 점수 표: Gower + 이어진 짝 가산점."""
    fig = {f["id"]: f for f in figs}
    names = search_names(figs)
    return np.array([[score_with_bonus(fig[a], fig[b], names) for b in ids] for a in ids])


# ---- 핵심 계산 ----
def text_scores_abs(lsa, sroberta):
    """글 점수 표(0~1): LSA와 sroberta가 잰 닮은 정도의 평균. 정답마다 1등을 1로 올리지 않는다."""
    off = ~np.eye(len(lsa), dtype=bool)                # 자기 자신을 뺀 칸
    a = np.clip(lsa, 0, 1)                             # LSA: 음수(안 닮음)는 0으로
    lo, hi = sroberta[off].min(), sroberta[off].max()  # sroberta는 남남도 0.5쯤 나와서
    b = np.clip((sroberta - lo) / (hi - lo), 0, 1)     # 전체 짝의 최저를 0, 최고를 1로 편다
    return (a + b) / 2


def final_scores(attr, text):
    """0~99점으로 바꾼 최종 점수. 정답 자신(대각선)은 100."""
    raw = (1 - TEXT_SHARE) * attr + TEXT_SHARE * text
    points = raw / MAX_RAW * 99
    np.fill_diagonal(points, 100)
    return points


def build_scores():
    figs = load_figures()
    ids, tab = tables(("sroberta",))
    return figs, ids, final_scores(attribute_scores(figs, ids), text_scores_abs(tab["lsa"], tab["sroberta"]))


# ---- 출력 ----
if __name__ == "__main__":
    figs, ids, points = build_scores()
    name = {f["id"]: f["name"] for f in figs}
    if len(sys.argv) > 1:
        i = [name[x] for x in ids].index(sys.argv[1])
        order = [j for j in np.argsort(-points[i], kind="stable") if j != i]
        for r, j in enumerate(order[:int(sys.argv[2]) if len(sys.argv) > 2 else 10], 1):
            print(f"{r:>3}. {name[ids[j]]} {points[i, j]:.0f}점")
    else:
        rows = [[round(float(x), 2) for x in row] for row in points]
        lines = ",\n".join("  " + json.dumps(r) for r in rows)
        OUT.write_text(f'{{"ids": {json.dumps(ids)},\n"scores": [\n{lines}\n]}}\n', encoding="utf-8")
        print(f"저장: {OUT.name} ({len(ids)}×{len(ids)})")
