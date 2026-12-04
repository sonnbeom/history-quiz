# rank.py — 한 인물을 기준으로 다른 인물들의 Gower 점수 순위를 항목별 점수와 함께 출력한다.
# 사용법: python rank.py 세종대왕 [보여줄 개수]
import sys
from load_data import load_figures
from similarity import gower  # 사용자가 직접 친 핵심 채점 코드

LABELS = {"era": "시대", "state": "국가", "roles": "역할", "fields": "분야", "year": "연도"}

def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "세종대왕"
    top_n = int(sys.argv[2]) if len(sys.argv) > 2 else 10

    figures = load_figures()
    by_name = {f["name"]: f for f in figures}
    if name not in by_name:
        hits = [n for n in by_name if name in n]  # 이름 일부만 쳐도 후보를 보여 준다
        print("없는 이름입니다. 비슷한 이름:", hits or "없음")
        return

    target = by_name[name]
    scored = [(gower(target, other), other) for other in figures if other is not target]
    scored.sort(key=lambda x: x[0][0], reverse=True)  # 총점 높은 순

    print(f"== {name} ({target['era']}, {target['state']}) 기준 상위 {top_n}명")
    for (total, parts), other in scored[:top_n]:
        detail = "  ".join(f"{LABELS[k]} {v:.2f}" for k, v in parts.items())
        print(f"{other['name']:<10} {total:.3f}   {detail}")

if __name__ == "__main__":
    main()
