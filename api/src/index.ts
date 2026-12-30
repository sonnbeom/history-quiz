import { Hono, type Context } from 'hono'
import { getCookie, setCookie } from 'hono/cookie'
import { adminStats, isAdmin } from './admin'
import { isFigure, rankAll } from './content'
import { isOpenDate, kstDate } from './date'
import { giveUp, loadState, puzzleOf, saveAttempt } from './game'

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

app.get('/today', async (c) => {
  const date = kstDate()
  const answer = await puzzleOf(c.env.DB, date)
  if (!answer) return fail(c, 503, NO_PUZZLE)
  return c.json(await loadState(c.env.DB, player(c), date, answer))
})

app.post('/guess', async (c) => {
  const { date, figure_id } = await body(c)
  if (!isOpenDate(date)) return fail(c, 400, '이미 지나간 인물이오.')
  if (!isFigure(figure_id)) return fail(c, 400, '명부에 없는 이름이오.')
  const answer = await puzzleOf(c.env.DB, date)
  if (!answer) return fail(c, 503, NO_PUZZLE)
  const id = player(c)
  await saveAttempt(c.env.DB, id, date, figure_id, answer)
  const state = await loadState(c.env.DB, id, date, answer)
  // 이미 낸 인물이면 목록에 있으므로 그대로 돌려준다. 없으면 끝난 문제라 저장되지 않은 것이다.
  if (!state.attempts.some((a) => a.figure_id === figure_id)) return fail(c, 409, '이미 끝난 놀이오.')
  return c.json(state)
})

app.post('/reveal', async (c) => {
  const { date } = await body(c)
  if (!isOpenDate(date)) return fail(c, 400, '이미 지나간 인물이오.')
  const answer = await puzzleOf(c.env.DB, date)
  if (!answer) return fail(c, 503, NO_PUZZLE)
  const id = player(c)
  await giveUp(c.env.DB, id, date, answer)
  const state = await loadState(c.env.DB, id, date, answer)
  if (state.status === 'playing') return fail(c, 403, '다섯 번 틀린 뒤에 물을 수 있소.')
  return c.json(state)
})

app.get('/ranking', async (c) => {
  const date = c.req.query('date')
  if (!isOpenDate(date)) return fail(c, 400, '이미 지나간 인물이오.')
  const answer = await puzzleOf(c.env.DB, date)
  if (!answer) return fail(c, 503, NO_PUZZLE)
  const state = await loadState(c.env.DB, player(c), date, answer)
  if (state.status === 'playing') return fail(c, 403, '놀이를 끝낸 뒤에 볼 수 있소.')
  return c.json(rankAll(answer))
})

app.get('/admin/stats', async (c) => {
  if (!(await isAdmin(c.req.header('authorization'), c.env.ADMIN_KEY))) return fail(c, 401, '열쇠가 맞지 않소.')
  return c.json(await adminStats(c.env.DB))
})

app.notFound((c) => c.json({ error: '없는 주소요.' }, 404))

export default app
