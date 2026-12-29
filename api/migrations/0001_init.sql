CREATE TABLE daily_puzzle (
  date      TEXT PRIMARY KEY,        -- 한국 시간 'YYYY-MM-DD'
  figure_id TEXT NOT NULL
) WITHOUT ROWID;

CREATE TABLE attempts (
  player_id  TEXT NOT NULL,          -- 익명 쿠키의 무작위 id
  date       TEXT NOT NULL,
  attempt_no INTEGER NOT NULL CHECK (attempt_no >= 1),
  figure_id  TEXT NOT NULL,
  created_at TEXT NOT NULL,          -- UTC
  PRIMARY KEY (player_id, date, attempt_no),
  UNIQUE (player_id, date, figure_id)
) WITHOUT ROWID;

CREATE TABLE results (               -- 끝난 문제만. 줄이 없으면 푸는 중
  player_id     TEXT NOT NULL,
  date          TEXT NOT NULL,
  status        TEXT NOT NULL CHECK (status IN ('solved', 'gave_up')),
  attempt_count INTEGER NOT NULL,
  finished_at   TEXT NOT NULL,       -- UTC
  PRIMARY KEY (player_id, date)
) WITHOUT ROWID;
