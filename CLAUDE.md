# history-quiz

진행 상황은 `docs/progress.md`의 "현재 상태"부터 본다.

## 토큰 절약 규칙
- 큰 파일은 통째로 읽지 않는다: `content/review_archive.md`(42만 바이트), `content/hints.json`(22만), `content/figures.json`(14만), `content/research/exam_figures.md`(4만), `content/schema.md`(2만), `docs/progress_archive.md`.
  - 인물 데이터: `node tools/extract.js id1 id2 --hints --conf` (node가 PATH에 없으면 `"/c/Program Files/Adobe/Adobe Creative Cloud Experience/libs/node.exe"`)
  - 나머지: Grep으로 필요한 id·이름·절만.
- 이미지 검수는 `node tools/contact_sheet.js`로 한 장에 모아 본다. `ref-image/ref-screen/` 캡처는 꼭 필요할 때만 연다.
- 에이전트에게 넘길 때는 대상 인물 데이터를 프롬프트에 넣어 주고, 검수는 10명 이하씩 맡긴다.
- 보고는 짧게.
