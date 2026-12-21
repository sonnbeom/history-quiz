# ndcg.py — 5단계 본 시험 채점. 방법마다 상위 10명이 AI 등급 높은 사람을 위에 모았는지 nDCG@10으로 잰다.
# 표 방법(gower)은 종합 등급, 글 방법은 관계·역할 등급(collect_judgments.text_grade)으로 채점한다.
# 이득은 등급 그대로(3·2·1·0)와 2^등급−1 둘 다 계산한다(2026-12-21 사용자 결정).
# 사용법: python ndcg.py
import math
import random
from load_data import load_figures
from judge import pool
from collect_judgments import collect

TARGETS = [("김옥균", "gim-ok-gyun"), ("김구", "gim-gu"), ("영조", "yeongjo"),
           ("박정희", "bak-jeong-hui"), ("장보고", "jang-bo-go"), ("성왕(백제)", "seongwang-baekje"),
           ("정도전", "jeong-do-jeon"), ("왕건", "wang-geon"), ("최우", "choe-u"),
           ("김원봉", "gim-won-bong"), ("흥선 대원군", "heungseon-daewongun"), ("김정희", "gim-jeong-hui")]
GAINS = {"그대로": lambda g: g, "2^g-1": lambda g: 2 ** g - 1}


def dcg(gains):
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg(ranked, grade, gain, k=10):
    """ranked: 방법이 낸 순위(이름). grade: 후보 전체의 등급. 이상적 순위는 후보 전체에서 뽑는다."""
    got = dcg([gain(grade[n]) for n in ranked[:k]])
    best = dcg(sorted((gain(g) for g in grade.values()), reverse=True)[:k])
    return got / best if best else 0.0


def bootstrap(a, b, n=1000, seed=0):
    """정답 인물을 n번 다시 뽑아(복원 추출) 평균 차이 a−b를 잰다. → (a가 이긴 비율, 차이 95% 구간)."""
    rng = random.Random(seed)
    k = len(a)
    diffs = []
    for _ in range(n):
        idx = [rng.randrange(k) for _ in range(k)]
        diffs.append(sum(a[i] - b[i] for i in idx) / k)
    diffs.sort()
    return sum(d > 0 for d in diffs) / n, (diffs[int(n * 0.025)], diffs[int(n * 0.975) - 1])


if __name__ == "__main__":
    figs = load_figures()
    name_of = {f["id"]: f["name"] for f in figs}
    by_name = {f["name"]: f for f in figs}
    table = {}  # (방법, 이득) → [정답 인물별 점수]
    for target, slug in TARGETS:
        overall, _, text = collect(target, slug)
        for method, ids in pool(by_name[target], figs).items():
            ranked = [name_of[i] for i in ids]
            grade = overall if method == "gower" else text
            for gname, gain in GAINS.items():
                table.setdefault((method, gname), []).append(ndcg(ranked, grade, gain))
    print("방법      채점 등급   이득     " + "  ".join(t for t, _ in TARGETS) + "   평균")
    for (method, gname), vals in table.items():
        kind = "종합" if method == "gower" else "관계·역할"
        cells = "  ".join(f"{v:.3f}" for v in vals)
        print(f"{method:9} {kind:6} {gname:6}  {cells}   {sum(vals) / len(vals):.3f}")
    for gname in GAINS:
        text = {m: v for (m, g), v in table.items() if g == gname and m != "gower"}
        best = max(text, key=lambda m: sum(text[m]))
        print(f"\n[bootstrap, 이득 {gname}] 1위 {best}와 나머지 비교: 이긴 비율 / 평균 차이 95% 구간")
        for m in text:
            if m != best:
                win, (lo, hi) = bootstrap(text[best], text[m])
                print(f"  {best} − {m:9}  {win:.1%}  [{lo:+.3f}, {hi:+.3f}]")
