import type { EventKind } from './types'

const KINDS: readonly EventKind[] = ['open', 'next', 'share', 'save', 'ranking', 'source', 'notes', 'rules']
export const isKind = (v: unknown): v is EventKind => KINDS.includes(v as EventKind)

/** 한 브라우저가 하루에 남길 수 있는 줄. 장난으로 DB 한도를 다 쓰지 못하게 한다. */
const MAX_A_DAY = 300

export const saveEvent = (db: D1Database, player: string, date: string, round: number | null, kind: EventKind) =>
  db
    .prepare(
      `INSERT INTO events (player_id, date, round, kind, created_at)
       SELECT ?1, ?2, ?3, ?4, ?5 WHERE (SELECT COUNT(*) FROM events WHERE date = ?2 AND player_id = ?1) < ?6`,
    )
    .bind(player, date, round, kind, new Date().toISOString(), MAX_A_DAY)
    .run()
