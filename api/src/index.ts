import { Hono, type Context } from 'hono'
import { getCookie, setCookie } from 'hono/cookie'
import { adminStats, isAdmin } from './admin'
import { isFigure, rankAll } from './content'
import { isOpenDate, kstDate } from './date'
import { canPlay, currentRound, loadState, puzzleOf, saveAttempt } from './game'

type Env = { Bindings: { DB: D1Database; ADMIN_KEY?: string } }
const app = new Hono<Env>().basePath('/api')

const COOKIE = 'player'
const UUID = /^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$/

/** 익명 쿠키를 읽고, 없으면 만든다. */
function player(c: Context<Env>) {
  const old = getCookie(c, COOKIE)
  const id = old && UUID.test(old) ? old : crypto.randomUUID()
  // secure는 https에서만 켠다. 같은 와이파이의 휴대폰은 http로 연습판에 붙는다.
  // 올 때마다 기한을 늘린다(브라우저 상한이 400일).
  setCookie(c, COOKIE, id, { path: '/', httpOnly: true, secure: new URL(c.req.url).protocol === 'https:', sameSite: 'Lax', maxAge: 400 * 86_400 })
  return id
}

const fail = (c: Context<Env>, status: 400 | 401 | 403 | 409 | 503, error: string) => c.json({ error }, status)
const NO_PUZZLE = '아직 인물이 당도하지 않았소.'

async function body(c: Context<Env>): Promise<Record<string, unknown>> {
  const b: unknown = await c.req.json().catch(() => null)
  return b && typeof b === 'object' ? (b as Record<string, unknown>) : {}
}

app.use(async (c, next) => {
  await next()
  c.header('Cache-Control', 'no-store')
})

app.onError((e, c) => {
  console.error(e)
  return c.json({ error: '서버에 탈이 났소.' }, 500)
})

/** 'round'로 온 값. 없으면 fallback, 이상하면 null */
function roundOf(v: unknown, fallback: number) {
  if (v === undefined) return fallback
  const n = typeof v === 'string' ? Number(v) : v
  return typeof n === 'number' && Number.isInteger(n) && n >= 1 && n <= 1000 ? n : null
}

const BAD_ROUND = '그런 차례는 없소.'
const LOCKED = '앞 인물을 알아본 뒤에 만날 수 있소.'
const NO_MORE = '오늘은 더 모실 인물이 없소.'

app.get('/today', async (c) => {
  const date = kstDate()
  const id = player(c)
  const round = roundOf(c.req.query('round'), await currentRound(c.env.DB, id, date))
  if (!round) return fail(c, 400, BAD_ROUND)
  if (!(await canPlay(c.env.DB, id, date, round))) return fail(c, 409, LOCKED)
  const answer = await puzzleOf(c.env.DB, date, round)
  if (!answer) return round === 1 ? fail(c, 503, NO_PUZZLE) : fail(c, 409, NO_MORE)
  return c.json(await loadState(c.env.DB, id, date, round, answer))
})

app.post('/guess', async (c) => {
  const b = await body(c)
  const { date, figure_id } = b
  const round = roundOf(b.round, 1)
  if (!isOpenDate(date)) return fail(c, 400, '이미 지나간 인물이오.')
  if (!isFigure(figure_id)) return fail(c, 400, '명부에 없는 이름이오.')
  if (!round) return fail(c, 400, BAD_ROUND)
  const id = player(c)
  if (!(await canPlay(c.env.DB, id, date, round))) return fail(c, 409, LOCKED)
  const answer = await puzzleOf(c.env.DB, date, round)
  if (!answer) return fail(c, 503, NO_PUZZLE)
  await saveAttempt(c.env.DB, id, date, round, figure_id, answer)
  const state = await loadState(c.env.DB, id, date, round, answer)
  // 이미 낸 인물이면 목록에 있으므로 그대로 돌려준다. 없으면 끝난 문제라 저장되지 않은 것이다.
  if (!state.attempts.some((a) => a.figure_id === figure_id)) return fail(c, 409, '이미 끝난 놀이오.')
  return c.json(state)
})

app.get('/ranking', async (c) => {
  const date = c.req.query('date')
  const round = roundOf(c.req.query('round'), 1)
  if (!isOpenDate(date)) return fail(c, 400, '이미 지나간 인물이오.')
  if (!round) return fail(c, 400, BAD_ROUND)
  const id = player(c)
  if (!(await canPlay(c.env.DB, id, date, round))) return fail(c, 403, LOCKED)
  const answer = await puzzleOf(c.env.DB, date, round)
  if (!answer) return fail(c, 503, NO_PUZZLE)
  const state = await loadState(c.env.DB, id, date, round, answer)
  if (state.status === 'playing') return fail(c, 403, '놀이를 끝낸 뒤에 볼 수 있소.')
  return c.json(rankAll(answer))
})

app.get('/admin/stats', async (c) => {
  if (!(await isAdmin(c.req.header('authorization'), c.env.ADMIN_KEY))) return fail(c, 401, '열쇠가 맞지 않소.')
  return c.json(await adminStats(c.env.DB))
})

app.notFound((c) => c.json({ error: '없는 주소요.' }, 404))

export default app
