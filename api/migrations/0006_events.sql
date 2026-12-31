-- 이용자 반응: 화면을 열거나 버튼을 누른 것. 낸 이름과 결과는 attempts·results에 있다(2026-12-31부터).
CREATE TABLE events (
  id         INTEGER PRIMARY KEY,
  player_id  TEXT NOT NULL,          -- 익명 쿠키의 무작위 id
  date       TEXT NOT NULL,          -- 어느 날 문제에서 눌렀는지(한국 시간)
  round      INTEGER,                -- 몇째 인물에서 눌렀는지
  kind       TEXT NOT NULL,          -- 종류는 api/src/events.ts
  created_at TEXT NOT NULL           -- UTC
);
CREATE INDEX events_by_day ON events (date, player_id);
