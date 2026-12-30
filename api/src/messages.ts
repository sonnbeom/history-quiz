import { mentionsFigure } from './content'
import { kstDate } from './date'
import type { AdminMessage, Message, MessagePage } from './types'

const PER_PLAYER = 5
/** 쿠키를 지워 가며 도배해도 하루에 이만큼만 쌓인다. */
const PER_DAY = 300
const PAGE_SIZE = 5
const NICK_MAX = 12
const BODY_MAX = 300
const ANONYMOUS = '이름 모를 벗'

/** 보이지 않는 글자와 글 방향을 뒤집는 글자를 없앤다. 줄바꿈은 남긴다. */
const clean = (v: unknown) =>
  typeof v === 'string' ? v.replace(/\r\n?/g, '\n').replace(/[^\P{C}\n\u200d]/gu, '').replace(/\n{3,}/g, '\n\n').trim() : ''
const length = (s: string) => [...s].length

export type Draft = { nickname: string; body: string; isPublic: boolean }

/** 쓸 수 있는 글이면 다듬어서, 아니면 이유를 돌려준다. */
export function readDraft(b: Record<string, unknown>): Draft | string {
  const nickname = clean(b.nickname).replace(/\s+/g, ' ') || ANONYMOUS
  const body = clean(b.body)
  if (!body) return '한마디를 적어 주시오.'
  if (length(body) > BODY_MAX) return `한마디는 ${BODY_MAX}자까지 적을 수 있소.`
  if (length(nickname) > NICK_MAX) return `별명은 ${NICK_MAX}자까지 적을 수 있소.`
  if (/만든이|관리자|운영자|개발자/.test(nickname.replace(/\s/g, ''))) return '그 별명은 쓸 수 없소.'
  if (typeof b.is_public !== 'boolean') return '누구에게 보일지 골라 주시오.'
  return { nickname, body, isPublic: b.is_public }
}

/**
 * 저장하고 남에게 보이기 시작하는 날을 돌려준다. 하루 한도를 넘었으면 null.
 * 인물 이름이 든 글은 오늘의 정답을 퍼뜨릴 수 있어 다음 날부터 보인다. 정답인지와 관계없이 똑같이 미뤄서 정답을 떠볼 수 없다.
 */
export async function saveMessage(db: D1Database, player: string, { nickname, body, isPublic }: Draft) {
  const date = kstDate()
  const showFrom = mentionsFigure(`${nickname}\n${body}`) ? kstDate(1) : date
  const { meta } = await db
    .prepare(
      `INSERT INTO messages (player_id, nickname, body, is_public, date, show_from, created_at)
       SELECT ?1, ?2, ?3, ?4, ?5, ?6, ?7
       FROM (SELECT COUNT(*) AS n, COALESCE(SUM(player_id = ?1), 0) AS mine FROM messages WHERE date = ?5)
       WHERE n < ?8 AND mine < ?9`,
    )
    .bind(player, nickname, body, isPublic ? 1 : 0, date, showFrom, new Date().toISOString(), PER_DAY, PER_PLAYER)
    .run()
  return meta.changes ? showFrom : null
}

/** 새 글부터 한 쪽씩. 마지막 쪽을 넘으면 마지막 쪽을 준다. */
export async function publicMessages(db: D1Database, page: number): Promise<MessagePage> {
  const shown = 'FROM messages WHERE is_public = 1 AND hidden = 0 AND show_from <= ?'
  const today = kstDate()
  const total = (await db.prepare(`SELECT COUNT(*) AS n ${shown}`).bind(today).first<number>('n')) ?? 0
  const pages = Math.max(1, Math.ceil(total / PAGE_SIZE))
  const now = Math.min(page, pages)
  const { results } = await db
    .prepare(`SELECT id, nickname, body, date ${shown} ORDER BY id DESC LIMIT ? OFFSET ?`)
    .bind(today, PAGE_SIZE, (now - 1) * PAGE_SIZE)
    .all<Message>()
  return { messages: results, page: now, pages }
}

export async function allMessages(db: D1Database): Promise<AdminMessage[]> {
  const { results } = await db
    .prepare('SELECT id, nickname, body, date, is_public, hidden FROM messages ORDER BY id DESC LIMIT 300')
    .all<Message & { is_public: number; hidden: number }>()
  return results.map((m) => ({ ...m, is_public: !!m.is_public, hidden: !!m.hidden }))
}

export async function hideMessage(db: D1Database, id: number, hidden: boolean) {
  const { meta } = await db.prepare('UPDATE messages SET hidden = ? WHERE id = ?').bind(hidden ? 1 : 0, id).run()
  return meta.changes > 0
}
