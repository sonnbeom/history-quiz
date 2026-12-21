# collect_judgments.py — AI 판정 원본 3개(raw/{slug}_{1,2,3}.txt)를 CSV 하나로 합치고 종합 등급(가운데 값)을 낸다.
# 사용법: python collect_judgments.py 김옥균 gim-ok-gyun
import csv
import statistics
import sys
from pathlib import Path
from load_data import load_figures
from judge import grade, period_gap

DIR = Path(__file__).parent / "judgments"
REL_SCORE = {"같은 편": 3, "반대편": 3, "직접": 3, "후손": 1, "없음": 0}


def text_grade(rel, same_state, role):
    """글 방법 채점용(2026-12-21 사용자 결정): 시기·나라는 빼고 관계 점수와 역할 중 큰 값."""
    return max(REL_SCORE[rel], role)


def read_raw(path):
    """{이름: (관계, 같은 나라 bool, 역할 int)}. '#'로 시작하는 줄은 메모."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, rel, state, role = line.split("|")[:4]
        out[name] = (rel, state == "예", int(role))
    return out


def collect(target_name, slug):
    figs = {f["name"]: f for f in load_figures()}
    target = figs[target_name]
    runs = [read_raw(DIR / "raw" / f"{slug}_{i}.txt") for i in (1, 2, 3)]
    names = sorted(runs[0])
    assert all(set(r) == set(names) for r in runs), "세 판정의 후보가 다름"
    rows, grades = [], {}
    text = {n: int(statistics.median(text_grade(*r[n]) for r in runs)) for n in names}
    for n in names:
        gap = period_gap(target, figs[n])
        g = [grade(gap, *r[n]) for r in runs]
        grades[n] = int(statistics.median(g))
        rows.append([n] + [v for r in runs for v in (r[n][0], "예" if r[n][1] else "아니오", r[n][2])] + g)
    with open(DIR / f"{slug}.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["이름"] + [f"{k}{i}" for i in (1, 2, 3) for k in ("관계", "나라", "역할")] + ["등급1", "등급2", "등급3"])
        w.writerows(rows)
    return grades, {n: row[-3:] for n, row in zip(names, rows)}, text


if __name__ == "__main__":
    grades, each, _ = collect(sys.argv[1], sys.argv[2])
    agree = sum(len(set(v)) == 1 for v in each.values())
    print(f"세 번 모두 같은 등급: {agree}/{len(each)}")
    for g in (3, 2, 1, 0):
        print(g, " ".join(n for n in grades if grades[n] == g))
    split = {n: v for n, v in each.items() if len(set(v)) > 1}
    print("갈린 후보:", " ".join(f"{n}{v}" for n, v in split.items()))
    far = [n for n, v in each.items() if 0 in v and 3 in v]
    print("0과 3이 함께:", far or "없음")
