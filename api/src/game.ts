import { answerOf, figureIds, hintTexts, rankAll } from './content'
import { kstDate } from './date'
import { rememberPlayer } from './players'
import type { GameState, Level, Status, Via } from './types'

export const MAX_HINTS = 5
export const MAX_TRIES = 5

/** 앞으로 이만큼의 날에 '오늘의 인물'로 나올 사람은 이어 풀기에 내지 않는다. */
const KEEP_SECRET_DAYS = 30

/** 그날 round번째 인물. 둘째부터는 없으면 정해서 저장한다. 더 낼 인물이 없으면 null. */
export async function puzzleOf(db: D1Database, date: string, round = 1): Promise<string | null> {
  if (round === 1) return db.prepare('SELECT figure_id FROM daily_puzzle WHERE date = ?').bind(date).first<string>('figure_id')
  const saved = () => db.prepare('SELECT figure_id FROM extra_puzzle WHERE date = ? AND round = ?').bind(date, round).first<string>('figure_id')
  // 다른 차례와 같은 인물을 동시에 고르면 저장되지 않으므로 다시 고른다.
  for (let i = 0; i < 5; i++) {
    const id = (await saved()) ?? (await pickExtra(db, date))
    if (!id) return null
    await db.prepare('INSERT INTO extra_puzzle (date, round, figure_id) VALUES (?, ?, ?) ON CONFLICT DO NOTHING').bind(date, round, id).run()
    const now = await saved()
    if (now) return now
  }
  throw new Error('다음 인물을 정하지 못함')
}

/** 한 번도 안 나온 인물을 먼저, 그다음은 나온 지 오래된 인물부터 고른다. */
async function pickExtra(db: D1Database, date: string) {
  const until = kstDate(KEEP_SECRET_DAYS, Date.parse(date))
  const [soon, seen] = await db.batch<{ figure_id: string; last: string }>([
    db.prepare('SELECT figure_id FROM daily_puzzle WHERE date BETWEEN ?1 AND ?2 UNION SELECT figure_id FROM extra_puzzle WHERE date = ?1').bind(date, until),
    db.prepare(
      `SELECT figure_id, MAX(date) AS last FROM
       (SELECT figure_id, date FROM daily_puzzle WHERE date < ?1 UNION ALL SELECT figure_id, date FROM extra_puzzle)
       GROUP BY figure_id`,
    ).bind(date),
  ])
  const skip = new Set(soon!.results.map((r) => r.figure_id))
  const last = new Map(seen!.results.map((r) => [r.figure_id, r.last]))
  const left = figureIds.filter((id) => !skip.has(id))
  const oldest = left.map((id) => last.get(id) ?? '').sort()[0]
  const pool = left.filter((id) => (last.get(id) ?? '') === oldest)
  return pool[Math.floor(Math.random() * pool.length)] ?? null
}

/** 그날 이 사람이 마지막으로 이름을 대거나 포기한 차례. 아직 없으면 1 */
export async function currentRound(db: D1Database, player: string, date: string) {
  return (await db.prepare(`SELECT MAX(round) AS n FROM (SELECT round FROM attempts WHERE player_id = ?1 AND date = ?2
     UNION ALL SELECT round FROM results WHERE player_id = ?1 AND date = ?2)`).bind(player, date).first<number>('n')) ?? 1
}

/** 첫 인물이거나 바로 앞 인물이 끝났으면(맞힘·못 맞힘·포기) 도전할 수 있다. */
export async function canPlay(db: D1Database, player: string, date: string, round: number) {
  if (round === 1) return true
  return !!(await db.prepare('SELECT 1 AS ok FROM results WHERE player_id = ? AND date = ? AND round = ?').bind(player, date, round - 1).first())
}

export async function loadState(db: D1Database, player: string, date: string, round: number, answerId: string): Promise<GameState> {
  const [tries, result, rated] = await db.batch<Record<string, unknown>>([
    db.prepare('SELECT attempt_no, figure_id FROM attempts WHERE player_id = ? AND date = ? AND round = ? ORDER BY attempt_no').bind(player, date, round),
    db.prepare('SELECT round, status FROM results WHERE player_id = ? AND date = ? AND round <= ? ORDER BY round DESC').bind(player, date, round),
    db.prepare('SELECT level FROM ratings WHERE player_id = ? AND date = ? AND round = ?').bind(player, date, round),
  ])
  const rows = tries!.results as { attempt_no: number; figure_id: string }[]
  const finished = result!.results as { round: number; status: Status }[]
  const status = finished.find((r) => r.round === round)?.status ?? 'playing'
  const broken = finished.findIndex((r) => r.status !== 'solved')
  const ranked = new Map(rankAll(answerId).map((r) => [r.figure_id, r]))
  const wrong = rows.filter((r) => r.figure_id !== answerId).length
  const done = status !== 'playing'
  return {
    date,
    round,
    solved: finished.filter((r) => r.status === 'solved').length,
    streak: broken < 0 ? finished.length : broken,
    status,
    attempts: rows.map((r) => ({ no: r.attempt_no, ...ranked.get(r.figure_id)! })),
    hints: hintTexts(answerId).slice(0, done ? MAX_HINTS : Math.min(MAX_HINTS, wrong + 1)),
    ...(done && { answer: answerOf(answerId), rating: (rated!.results[0]?.level as Level | undefined) ?? null }),
  }
}

/**
 * 시도를 저장한다. 번호 매기기와 "끝난 문제인가" 검사를 INSERT 한 문장 안에서 해서
 * 동시에 두 번 눌러도 번호가 겹치거나 끝난 문제에 시도가 붙지 않는다.
 * 정답이거나 다섯 번을 다 썼으면 결과도 같은 batch(트랜잭션)로 저장한다.
 */
export async function saveAttempt(db: D1Database, player: string, date: string, round: number, figureId: string, answerId: string, via: Via) {
  const now = new Date().toISOString()
  const insert = db
    .prepare(
      `INSERT INTO attempts (player_id, date, round, attempt_no, figure_id, created_at)
       SELECT ?1, ?2, ?6, n, ?3, ?4
       FROM (SELECT COALESCE(MAX(attempt_no), 0) + 1 AS n FROM attempts WHERE player_id = ?1 AND date = ?2 AND round = ?6)
       WHERE n <= ?5 AND NOT EXISTS (SELECT 1 FROM results WHERE player_id = ?1 AND date = ?2 AND round = ?6)
       ON CONFLICT DO NOTHING`,
    )
    .bind(player, date, figureId, now, MAX_TRIES, round)
  const finish = db
    .prepare(
      `INSERT INTO results (player_id, date, round, status, attempt_count, finished_at)
       SELECT ?1, ?2, ?6, CASE WHEN SUM(figure_id = ?3) > 0 THEN 'solved' ELSE 'gave_up' END, COUNT(*), ?4
       FROM attempts WHERE player_id = ?1 AND date = ?2 AND round = ?6
       HAVING SUM(figure_id = ?3) > 0 OR COUNT(*) >= ?5
       ON CONFLICT DO NOTHING`,
    )
    .bind(player, date, answerId, now, MAX_TRIES, round)
  await db.batch([insert, finish, rememberPlayer(db, player, via)])
}

/** 아직 안 끝난 인물을 포기로 끝낸다. 이름을 한 번도 안 댔어도 된다. */
export async function giveUp(db: D1Database, player: string, date: string, round: number, via: Via) {
  const finish = db
    .prepare(
      `INSERT INTO results (player_id, date, round, status, attempt_count, finished_at)
       SELECT ?1, ?2, ?3, 'gave_up', COUNT(*), ?4 FROM attempts WHERE player_id = ?1 AND date = ?2 AND round = ?3
       ON CONFLICT DO NOTHING`,
    )
    .bind(player, date, round, new Date().toISOString())
  await db.batch([finish, rememberPlayer(db, player, via)])
}

export const isLevel = (v: unknown): v is Level => v === 'easy' || v === 'fit' || v === 'hard'

/** 끝난 인물에만 답할 수 있다. 다시 답하면 바뀐다. 안 끝난 인물이면 false */
export async function rate(db: D1Database, player: string, date: string, round: number, level: Level) {
  const { meta } = await db
    .prepare(
      `INSERT INTO ratings (player_id, date, round, level, created_at)
       SELECT player_id, date, round, ?4, ?5 FROM results WHERE player_id = ?1 AND date = ?2 AND round = ?3
       ON CONFLICT DO UPDATE SET level = excluded.level, created_at = excluded.created_at`,
    )
    .bind(player, date, round, level, new Date().toISOString())
    .run()
  return meta.changes > 0
}
