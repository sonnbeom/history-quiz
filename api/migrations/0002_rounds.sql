-- 맞히면 같은 날 다음 인물에 이어서 도전한다. round 1이 daily_puzzle의 인물이다.
CREATE TABLE extra_puzzle (          -- 둘째 인물부터. 누가 처음 그 차례에 닿을 때 정하고, 그날은 모두 같다
  date      TEXT NOT NULL,
  round     INTEGER NOT NULL CHECK (round >= 2),
  figure_id TEXT NOT NULL,
  PRIMARY KEY (date, round),
  UNIQUE (date, figure_id)
) WITHOUT ROWID;

CREATE TABLE attempts_new (
  player_id  TEXT NOT NULL,          -- 익명 쿠키의 무작위 id
  date       TEXT NOT NULL,
  round      INTEGER NOT NULL DEFAULT 1 CHECK (round >= 1),
  attempt_no INTEGER NOT NULL CHECK (attempt_no >= 1),
  figure_id  TEXT NOT NULL,
  created_at TEXT NOT NULL,          -- UTC
  PRIMARY KEY (player_id, date, round, attempt_no),
  UNIQUE (player_id, date, round, figure_id)
) WITHOUT ROWID;
INSERT INTO attempts_new (player_id, date, attempt_no, figure_id, created_at)
  SELECT player_id, date, attempt_no, figure_id, created_at FROM attempts;
DROP TABLE attempts;
ALTER TABLE attempts_new RENAME TO attempts;

CREATE TABLE results_new (           -- 끝난 문제만. 줄이 없으면 푸는 중
  player_id     TEXT NOT NULL,
  date          TEXT NOT NULL,
  round         INTEGER NOT NULL DEFAULT 1 CHECK (round >= 1),
  status        TEXT NOT NULL CHECK (status IN ('solved', 'gave_up')),
  attempt_count INTEGER NOT NULL,
  finished_at   TEXT NOT NULL,       -- UTC
  PRIMARY KEY (player_id, date, round)
) WITHOUT ROWID;
INSERT INTO results_new (player_id, date, status, attempt_count, finished_at)
  SELECT player_id, date, status, attempt_count, finished_at FROM results;
DROP TABLE results;
ALTER TABLE results_new RENAME TO results;
