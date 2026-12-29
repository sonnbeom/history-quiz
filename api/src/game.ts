import { answerOf, hintTexts, rankAll } from './content'
import type { GameState, Status } from './types'

export const MAX_HINTS = 5
export const REVEAL_AFTER = 5

export async function puzzleOf(db: D1Database, date: string) {
  return db.prepare('SELECT figure_id FROM daily_puzzle WHERE date = ?').bind(date).first<string>('figure_id')
}

export async function loadState(db: D1Database, player: string, date: string, answerId: string): Promise<GameState> {
  const [tries, result] = await db.batch<Record<string, unknown>>([
    db.prepare('SELECT attempt_no, figure_id FROM attempts WHERE player_id = ? AND date = ? ORDER BY attempt_no').bind(player, date),
    db.prepare('SELECT status FROM results WHERE player_id = ? AND date = ?').bind(player, date),
  ])
  const rows = tries!.results as { attempt_no: number; figure_id: string }[]
  const status = (result!.results[0]?.status as Status | undefined) ?? 'playing'
  const ranked = new Map(rankAll(answerId).map((r) => [r.figure_id, r]))
  const wrong = rows.filter((r) => r.figure_id !== answerId).length
  const done = status !== 'playing'
  return {
    date,
    status,
    attempts: rows.map((r) => ({ no: r.attempt_no, ...ranked.get(r.figure_id)! })),
    hints: hintTexts(answerId).slice(0, done ? MAX_HINTS : Math.min(MAX_HINTS, wrong + 1)),
    can_reveal: !done && wrong >= REVEAL_AFTER,
    ...(done && { answer: answerOf(answerId) }),
  }
}

/**
 * 시도를 저장한다. 번호 매기기와 "끝난 문제인가" 검사를 INSERT 한 문장 안에서 해서
 * 동시에 두 번 눌러도 번호가 겹치거나 끝난 문제에 시도가 붙지 않는다.
 * 정답이면 결과도 같은 batch(트랜잭션)로 저장한다.
 */
export async function saveAttempt(db: D1Database, player: string, date: string, figureId: string, answerId: string) {
  const now = new Date().toISOString()
  const insert = db
    .prepare(
      `INSERT INTO attempts (player_id, date, attempt_no, figure_id, created_at)
       SELECT ?1, ?2, n, ?3, ?4
       FROM (SELECT COALESCE(MAX(attempt_no), 0) + 1 AS n FROM attempts WHERE player_id = ?1 AND date = ?2)
       WHERE NOT EXISTS (SELECT 1 FROM results WHERE player_id = ?1 AND date = ?2)
       ON CONFLICT DO NOTHING`,
    )
    .bind(player, date, figureId, now)
  if (figureId !== answerId) return void (await insert.run())
  const finish = db
    .prepare(
      `INSERT INTO results (player_id, date, status, attempt_count, finished_at)
       SELECT player_id, date, 'solved', attempt_no, ?4 FROM attempts
       WHERE player_id = ?1 AND date = ?2 AND figure_id = ?3
       ON CONFLICT DO NOTHING`,
    )
    .bind(player, date, answerId, now)
  await db.batch([insert, finish])
}

/** 5번 이상 틀렸고 아직 안 끝났을 때만 "포기"로 저장한다. */
export async function giveUp(db: D1Database, player: string, date: string, answerId: string) {
  await db
    .prepare(
      `INSERT INTO results (player_id, date, status, attempt_count, finished_at)
       SELECT ?1, ?2, 'gave_up', n, ?4
       FROM (SELECT COUNT(*) AS n FROM attempts WHERE player_id = ?1 AND date = ?2 AND figure_id <> ?3)
       WHERE n >= ?5
       ON CONFLICT DO NOTHING`,
    )
    .bind(player, date, answerId, new Date().toISOString(), REVEAL_AFTER)
    .run()
}
