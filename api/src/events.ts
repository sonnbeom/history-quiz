import { viaOf } from './players'
import type { EventKind } from './types'

const KINDS: readonly EventKind[] = ['open', 'next', 'share', 'save', 'ranking', 'source', 'notes', 'rules']
export const isKind = (v: unknown): v is EventKind => KINDS.includes(v as EventKind)

/**
 * 어디서 왔는지. from은 소문내기 링크면 'share', 아니면 앞 사이트의 이름(없으면 빈 글자)이다.
 * 주소 전체는 받지 않는다. 카톡은 앞 사이트를 안 알려 주므로 카톡 안의 창이면 kakao로 본다.
 */
export function sourceOf(from: unknown, userAgent: string | undefined, self: string) {
  if (typeof from !== 'string') return null
  const host = from.toLowerCase().replace(/^www\./, '')
  if (host === 'share') return 'share'
  if (!host || host === self) return viaOf(userAgent) === 'kakao' ? 'kakao' : 'direct'
  if (!/^[a-z0-9.-]{1,60}$/.test(host)) return 'other'
  if (/(^|\.)naver\.(com|me)$/.test(host)) return 'naver'
  if (/(^|\.)google(\.[a-z]{2,3}){1,2}$/.test(host)) return 'google'
  if (/(^|\.)daum\.net$/.test(host)) return 'daum'
  if (/(^|\.)kakao(talk)?(\.|$)/.test(host)) return 'kakao'
  return host
}

/** 한 브라우저가 하루에 남길 수 있는 줄. 장난으로 DB 한도를 다 쓰지 못하게 한다. */
const MAX_A_DAY = 300

export const saveEvent = (db: D1Database, player: string, date: string, round: number | null, kind: EventKind, source: string | null = null) =>
  db
    .prepare(
      `INSERT INTO events (player_id, date, round, kind, created_at, source)
       SELECT ?1, ?2, ?3, ?4, ?5, ?7 WHERE (SELECT COUNT(*) FROM events WHERE date = ?2 AND player_id = ?1) < ?6`,
    )
    .bind(player, date, round, kind, new Date().toISOString(), MAX_A_DAY, source)
    .run()
