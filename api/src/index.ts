import { Hono, type Context } from 'hono'
import { getCookie, setCookie } from 'hono/cookie'
import { adminStats, isAdmin } from './admin'
import { isFigure, rankAll } from './content'
import { isOpenDate, kstDate } from './date'
import { allMessages, hideMessage, publicMessages, readDraft, saveMessage } from './messages'
import { canPlay, currentRound, giveUp, isLevel, loadState, rate, puzzleOf, saveAttempt } from './game'
import { isKind, saveEvent, sourceOf } from './events'
import { dayReport } from './report'
import { isRobot, saveVisit, setExcluded, viaOf } from './players'

type Env = { Bindings: { DB: D1Database; ADMIN_KEY?: string } }
const app = new Hono<Env>().basePath('/api')

const COOKIE = 'player'
const UUID = /^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$/

/** 이미 있는 익명 쿠키. 없거나 이상하면 null */
function oldPlayer(c: Context<Env>) {
  const id = getCookie(c, COOKIE)
  return id && UUID.test(id) ? id : null
}

/** 익명 쿠키를 읽고, 없으면 만든다. */
function player(c: Context<Env>) {
  const id = oldPlayer(c) ?? crypto.randomUUID()
  // secure는 https에서만 켠다. 같은 와이파이의 휴대폰은 http로 연습판에 붙는다.
  // 올 때마다 기한을 늘린다(브라우저 상한이 400일).
  setCookie(c, COOKIE, id, { path: '/', httpOnly: true, secure: new URL(c.req.url).protocol === 'https:', sameSite: 'Lax', maxAge: 400 * 86_400 })
  return id
}

const via = (c: Context<Env>) => viaOf(c.req.header('user-agent'))

const fail = (c: Context<Env>, status: 400 | 401 | 403 | 404 | 409 | 429 | 503, error: string) => c.json({ error }, status)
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
const LOCKED = '앞 인물을 마친 뒤에 만날 수 있소.'
const NO_MORE = '오늘은 더 모실 인물이 없소.'

app.get('/today', async (c) => {
  const date = kstDate()
  const id = player(c)
  const round = roundOf(c.req.query('round'), await currentRound(c.env.DB, id, date))
  if (!round) return fail(c, 400, BAD_ROUND)
  if (!(await canPlay(c.env.DB, id, date, round))) return fail(c, 409, LOCKED)
  const answer = await puzzleOf(c.env.DB, date, round)
  if (!answer) return round === 1 ? fail(c, 503, NO_PUZZLE) : fail(c, 409, NO_MORE)
  const [state] = await Promise.all([loadState(c.env.DB, id, date, round, answer), saveVisit(c.env.DB, id, date, c.req.header('user-agent'))])
  return c.json(state)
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
  await saveAttempt(c.env.DB, id, date, round, figure_id, answer, via(c))
  const state = await loadState(c.env.DB, id, date, round, answer)
  // 이미 낸 인물이면 목록에 있으므로 그대로 돌려준다. 없으면 끝난 문제라 저장되지 않은 것이다.
  if (!state.attempts.some((a) => a.figure_id === figure_id)) return fail(c, 409, '이미 끝난 놀이오.')
  return c.json(state)
})

app.post('/give-up', async (c) => {
  const b = await body(c)
  const { date } = b
  const round = roundOf(b.round, 1)
  if (!isOpenDate(date)) return fail(c, 400, '이미 지나간 인물이오.')
  if (!round) return fail(c, 400, BAD_ROUND)
  const id = player(c)
  if (!(await canPlay(c.env.DB, id, date, round))) return fail(c, 409, LOCKED)
  const answer = await puzzleOf(c.env.DB, date, round)
  if (!answer) return fail(c, 503, NO_PUZZLE)
  await giveUp(c.env.DB, id, date, round, via(c))
  return c.json(await loadState(c.env.DB, id, date, round, answer))
})

app.post('/rate', async (c) => {
  const b = await body(c)
  const round = roundOf(b.round, 1)
  if (!isOpenDate(b.date)) return fail(c, 400, '이미 지나간 인물이오.')
  if (!round || !isLevel(b.level)) return fail(c, 400, '잘못된 요청이오.')
  if (!(await rate(c.env.DB, player(c), b.date, round, b.level))) return fail(c, 409, '놀이를 끝낸 뒤에 답할 수 있소.')
  return c.json({ ok: true })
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

/** 반응 기록. 쿠키가 아직 없으면 누구인지 이을 수 없어 적지 않는다. */
app.post('/event', async (c) => {
  const b = await body(c)
  const round = roundOf(b.round, 1)
  if (!isKind(b.kind) || !round) return fail(c, 400, '잘못된 요청이오.')
  const id = oldPlayer(c)
  const ua = c.req.header('user-agent')
  const source = b.kind === 'open' ? sourceOf(b.from, ua, new URL(c.req.url).hostname) : null
  if (id && !isRobot(ua)) await saveEvent(c.env.DB, id, isOpenDate(b.date) ? b.date : kstDate(), b.round === undefined ? null : round, b.kind, source)
  return c.json({ ok: true })
})

app.get('/messages', async (c) => {
  const page = Number(c.req.query('page') ?? 1)
  if (!Number.isSafeInteger(page) || page < 1) return fail(c, 400, '잘못된 요청이오.')
  return c.json(await publicMessages(c.env.DB, page))
})

app.post('/messages', async (c) => {
  const draft = readDraft(await body(c))
  if (typeof draft === 'string') return fail(c, 400, draft)
  const showFrom = await saveMessage(c.env.DB, player(c), draft)
  if (!showFrom) return fail(c, 429, '오늘은 한마디를 더 받을 수 없소. 내일 다시 들러 주시오.')
  return c.json({ show_from: showFrom })
})

app.use('/admin/*', async (c, next) => {
  if (!(await isAdmin(c.req.header('authorization'), c.env.ADMIN_KEY))) return fail(c, 401, '열쇠가 맞지 않소.')
  await next()
})

app.get('/admin/messages', async (c) => c.json(await allMessages(c.env.DB)))

app.post('/admin/messages/:id', async (c) => {
  const { hidden } = await body(c)
  const id = Number(c.req.param('id'))
  if (!Number.isSafeInteger(id) || typeof hidden !== 'boolean') return fail(c, 400, '잘못된 요청이오.')
  if (!(await hideMessage(c.env.DB, id, hidden))) return fail(c, 404, '없는 글이오.')
  return c.json({ ok: true })
})

app.get('/admin/stats', async (c) => {
  return c.json(await adminStats(c.env.DB, oldPlayer(c)))
})

app.get('/admin/report', async (c) => {
  const date = c.req.query('date') ?? ''
  if (!/^\d{4}-\d\d-\d\d$/.test(date) || date > kstDate()) return fail(c, 400, '잘못된 요청이오.')
  return c.json(await dayReport(c.env.DB, date))
})

/** 지금 이 브라우저를 현황에서 빼거나 다시 넣는다. */
app.post('/admin/me', async (c) => {
  const { excluded } = await body(c)
  if (typeof excluded !== 'boolean') return fail(c, 400, '잘못된 요청이오.')
  await setExcluded(c.env.DB, player(c), via(c), excluded)
  return c.json({ ok: true })
})

app.notFound((c) => c.json({ error: '없는 주소요.' }, 404))

export default app
