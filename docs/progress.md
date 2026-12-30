# 진행 상황 — 한국사 인물 맞히기 퀴즈 콘텐츠

새 세션에서는 이 파일만 읽고 이어서 진행한다. 이번 범위는 **콘텐츠만** (개발은 나중에 따로).

## 작업 규칙 (사용자 지시)
- 한 번에 한 단계만. 단계가 끝나면 5줄 이내로 보고(한 일 / 바뀐 파일 / 확인 방법 / 다음 단계 / 문제·결정 필요)하고 멈춘다. 사용자 승인 전에는 다음 단계로 가지 않는다.
- 단계마다 이 파일을 갱신하고 git 커밋한다.
- 범위 밖 작업은 하지 않고 보고에 제안으로만 적는다.
- 속성 값은 content/schema.md 목록 안에서만. 목록 변경은 보고에 제안 → 승인 후 반영.
- **앱 구성에 중요한 의사결정은 정할 때마다 md에 기록한다**(2026-12-29, 사소한 것은 제외). 무엇을·왜·버린 대안·한계를 적는다. ml은 `docs/ml_roadmap.md` "결정 기록"(실험 표는 별도 문서), 앱·서비스·배포는 `docs/app_design.md`.

## 에이전트 (.claude/agents/)
| 에이전트 | 산출물 | 비고 |
|---|---|---|
| exam-researcher | content/research/exam_figures.md | WebSearch, WebFetch |
| figure-db-builder | content/schema.md, content/figures.json | model: sonnet |
| hint-writer | content/hints.json | 힌트 5개, 1번 가장 어려움 |
| fact-checker | content/review.md | WebSearch, WebFetch, 독립 검수, 파일 수정 안 함 |

참고: 에이전트 파일은 만든 세션에서는 바로 로드되지 않는다. 그 세션에서는 general-purpose 에이전트에게 해당 정의 파일을 읽고 따르게 해서 실행했다. 새 세션에서는 이름으로 바로 호출하면 된다.

## 단계
- [x] 1. exam-researcher → exam_figures.md (2026-11-26 완료, 사용자 승인 대기)
- [x] 2. figure-db-builder → schema.md (2026-11-26)
- [x] 3. 샘플 10명: figure-db-builder → hint-writer → fact-checker 반복 (2026-11-26 완료, 4차 검수 통과)
- [x] 4. 나머지 인물 힌트·검수 — 전 묶음 완료(119명 검수 통과, 2026-11-28)
- [x] 5. 최종 정리: 전체 인물 수, 시대별 분포, 자주 나온 검수 문제, 사용자가 직접 확인할 출처 이용 조건 — docs/final_summary.md (2026-11-28)

## 현재 상태 (새 세션은 여기부터) — 2026-12-29
- 콘텐츠(인물 119명·힌트 595개) 전부 검수 통과. 요약은 `docs/final_summary.md`.
- 인물 도트 이미지: 1차 35명 + 2차 8명 + 의천, 그때까지 44명 완료(`assets/portraits/`). 진행표·규칙은 `img-prompt/README.md`.
- **ml 완료(2026-12-29)**: 최종 점수표 `ml/scores.json`. 서비스 시퀀스 결정 완료(2026-12-29, `docs/service_sequence.md`). 수집 데이터·화면(UI 시안) 확정(2026-12-29, `docs/screen_data.md`). 서비스 이름은 **뉘시오**.
- **앱 1차 구현 완료(2026-12-29, 로컬에서만 확인)**: `api/`(Hono·D1, 테스트 9개), `web/`(React). 실행 방법은 `docs/app_design.md` "기술 스택".
- **배포함(2026-12-29)**: https://nwisio.pages.dev . (처음 올린 https://nwisio.nwisio.workers.dev 는 이름이 두 번 들어가 옮겼고, 2026-12-29 사용자 승인으로 삭제함.) **2026-12-30 공개**(사용자 결정으로 일정을 이틀 앞당김). 문제는 2027-04-27까지 있다. D1 `nwisio`에 정답 119일치(~2027-04-29), 순서 사본은 사용자 PC `private/daily_puzzle.sql`. 2027-04-29 전에 이어 넣어야 한다.
- **다시 배포하는 법**: 맨 위 폴더에서 `npm run deploy`.
- **도트 이미지**: 총 91명. 1순위 18명과 2순위 29명 완료. 남은 28명(모두 3순위)은 `img-prompt/todo.md`. 이미지 작업 중지 결정은 풀렸다.
- **2순위까지 이미지 완료(2026-12-29).** 3순위 28명을 더 만들지는 사용자가 정한다(안 만들면 갓 쓴 그림자로 나옴).
- **화면 말투를 사극풍으로 바꾸고 소문내기 버튼·링크 미리보기 추가(2026-12-29).** 기준은 `docs/screen_data.md` "말투".
- **관리자 페이지(2026-12-30):** `/admin`. 열쇠는 `private/admin_key.txt`와 Pages 비밀값 `ADMIN_KEY`(로컬은 `api/.dev.vars`). 이름을 낸 사람만 세고, 오늘 정답은 보여 주지 않는다. 코드는 `api/src/admin.ts`, `web/src/Admin.tsx`.
- **검색 등록 준비(2026-12-30):** `robots.txt`, `sitemap.xml`, 대표 주소, 화면이 뜨기 전 소개 글을 넣었다. 네이버·구글 소유 확인 코드는 사용자가 받아 오면 `web/index.html`에 넣는다.
- 구현은 Claude가 다 한다. 이력서에 쓸 만한 비중 있는 문제만 먼저 사용자와 토의한다. 구현 전에 정할 것은 모두 정했다(React, `workers.dev`로 시작, 정답 순서는 사용자 PC. `docs/app_design.md`).
- 앱 개발(ml만 코드 있음). 구조·스택·순서는 `docs/app_design.md`(2026-12-02 결정). 순서: ml(유사도, 사용자와 함께 설계) → 서비스 시퀀스 → 데이터·화면 → 프론트·백 구현. 지킬 점은 `docs/final_summary.md` 5·6절. ml 단계표는 `docs/ml_roadmap.md`(체크박스로 진행 표시). ml 기록은 `docs/ml_roadmap.md` "현재 위치".
- 지난 단계별 기록·TODO는 `docs/progress_archive.md`(Grep으로만 찾기).
- 환경: node는 PATH에 있음(2026-12-01 확인).

## 결정된 사항
- 2026-11-26: 사용자가 단계별 승인 없이 끝까지 진행하라고 지시했다("승인 없이 계속, 모두 허용"). 단계마다 progress 기록과 커밋은 계속한다. schema 변경 제안은 오케스트레이터가 판단해 반영하고 여기에 기록한다.
- 대상: 수능 기준 학생. 목표 인물 100~150명. 인물당 힌트 5개.
- 조사 기간: 기본 3년(수능 2025~2027학년도 본시험, 한능검 심화 2024~2026 시행), 인물 100명 미만이면 5년. 6·9월 모의평가 제외.

