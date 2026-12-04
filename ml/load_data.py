# load_data.py — 인물 데이터를 불러와서 유사도 계산에 쓸 값이 다 있는지 확인한다.
import json                      # JSON 파일을 파이썬 자료(리스트·딕셔너리)로 바꾸는 표준 라이브러리
from pathlib import Path         # 운영체제와 상관없이 파일 경로를 다루는 도구
from collections import Counter  # 값별 개수를 세는 도구

DATA_PATH = Path(__file__).resolve().parent.parent / "content" / "figures.json"

def load_figures():
    """figures.json을 읽고, 빈 활동 연도를 채운 인물 리스트를 돌려준다. 다른 단계 코드에서도 이 함수를 가져다 쓴다."""
    with open(DATA_PATH, encoding="utf-8") as f:  # 한글이 있으니 utf-8을 꼭 지정한다
        figures = json.load(f)                    # 결과: 딕셔너리 119개가 담긴 리스트

    # 결측치 처리(2026-12-04 결정): 시작 연도가 없으면 끝 연도로, 끝이 없으면 시작으로 채운다.
    for fig in figures:
        ap = fig["active_period"]  # 복사가 아니라 같은 딕셔너리를 가리킨다 → ap를 고치면 fig도 바뀐다
        if ap["start"] is None:
            ap["start"] = ap["end"]
        if ap["end"] is None:
            ap["end"] = ap["start"]
    return figures

# 아래 코드는 이 파일을 직접 실행할 때만 돈다(다른 파일이 import할 때는 돌지 않는다).
if __name__ == "__main__":
    figures = load_figures()
    print("인물 수:", len(figures))  # 119가 나와야 한다

    # Gower 틀에 들어갈 5개 항목. 인물마다 하나라도 빠져 있는지 검사한다.
    keys = ["era", "state", "roles", "fields", "active_period"]
    for fig in figures:
        missing = [k for k in keys if k not in fig]
        if missing:
            print("빠진 항목:", fig["id"], missing)

    # 시대와 국가에 어떤 값이 몇 명씩 있는지 본다.
    # 인접 시대·같은 시대 다른 나라에 줄 일부 점수를 정할 때 이 목록이 필요하다.
    print("\n[시대별 인물 수]")
    for era, n in Counter(f["era"] for f in figures).most_common():
        print(f"  {era}: {n}")

    print("\n[국가별 인물 수]")
    for state, n in Counter(f["state"] for f in figures).most_common():
        print(f"  {state}: {n}")

    # 역할·분야는 값이 여러 개인 목록이라 하나씩 풀어서 센다. Jaccard가 비교할 '스티커 종류'다.
    print("\n[역할 종류]", Counter(r for f in figures for r in f["roles"]))
    print("\n[분야 종류]", Counter(x for f in figures for x in f["fields"]))
    
    # 활동 연도 범위. None(값 없음)은 비교할 수 없으니 빼고 계산한다.
    starts = [f["active_period"]["start"] for f in figures if f["active_period"]["start"] is not None]
    ends = [f["active_period"]["end"] for f in figures if f["active_period"]["end"] is not None]
    print("\n활동 연도 범위:", min(starts), "~", max(ends))

    # 연도가 빈 인물을 따로 보여 준다(어떻게 채울지 정하려고).
    for f in figures:
        ap = f["active_period"]
        if ap["start"] is None or ap["end"] is None:
            print("  연도 빈 인물:", f["name"], ap)
