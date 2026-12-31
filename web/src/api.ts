import type { EventKind, GameState, Level, MessagePage, Scored } from '../../api/src/types'
export type { Answer, Attempt, GameState, Level, MessagePage, Scored } from '../../api/src/types'

export class ApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message)
  }
}

async function call<T>(path: string, body?: unknown): Promise<T> {
  let res: Response
  try {
    res = await fetch('/api' + path, {
      signal: AbortSignal.timeout(10_000),
      ...(body !== undefined && {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(body),
      }),
    })
  } catch {
    throw new ApiError('통신이 끊겼소.', 0)
  }
  const data = await res.json().catch(() => null)
  if (!res.ok || !data) throw new ApiError(data?.error ?? '서버에 탈이 났소.', res.status)
  return data as T
}

/** 반응을 적는다. 실패해도 놀이에는 상관없으니 기다리지도 알리지도 않는다. */
export function note(kind: EventKind, at?: { date: string; round: number }, from?: string) {
  void fetch('/api/event', {
    method: 'POST',
    keepalive: true,
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ kind, date: at?.date, round: at?.round, from }),
  }).catch(() => {})
}

/** round가 없으면 하던 차례를 준다. */
export const today = (round?: number) => call<GameState>('/today' + (round ? `?round=${round}` : ''))
export const guess = (date: string, round: number, figure_id: string) => call<GameState>('/guess', { date, round, figure_id })
export const giveUp = (date: string, round: number) => call<GameState>('/give-up', { date, round })
export const rate = (date: string, round: number, level: Level) => call<{ ok: true }>('/rate', { date, round, level })
export const ranking = (date: string, round: number) => call<Scored[]>(`/ranking?date=${date}&round=${round}`)
export const messages = (page: number) => call<MessagePage>('/messages?page=' + page)
export const sendMessage = (nickname: string, body: string, is_public: boolean) =>
  call<{ show_from: string }>('/messages', { nickname, body, is_public })
