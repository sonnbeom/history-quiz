import type { GameState, Scored } from '../../api/src/types'
export type { Answer, Attempt, GameState, Scored } from '../../api/src/types'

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
    throw new ApiError('연결이 끊겼습니다.', 0)
  }
  const data = await res.json().catch(() => null)
  if (!res.ok || !data) throw new ApiError(data?.error ?? '서버에 문제가 생겼습니다.', res.status)
  return data as T
}

export const today = () => call<GameState>('/today')
export const guess = (date: string, figure_id: string) => call<GameState>('/guess', { date, figure_id })
export const reveal = (date: string) => call<GameState>('/reveal', { date })
export const ranking = (date: string) => call<Scored[]>('/ranking?date=' + date)
