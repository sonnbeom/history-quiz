import { useCallback, useEffect, useRef, useState } from 'react'
import * as api from './api'
import { Done } from './Done'
import { byId, portrait, SHADOW, type Name } from './figures'
import { dayText, heat } from './format'
import { GuessForm } from './GuessForm'
import { paintBg } from './ilwolobongdo'
import { Messages } from './Messages'
import { Tries } from './Tries'

/** 받침이 있으면 '이'를 붙인다: 장수왕이라오, 김구라오 */
const josa = (name: string) => {
  const c = name.replace(/\(.*\)$/, '').trim().charCodeAt(name.replace(/\(.*\)$/, '').trim().length - 1) - 0xac00
  return c >= 0 && c < 11172 && c % 28 ? '이' : ''
}

function speech(state: api.GameState | null) {
  if (state?.status === 'solved') return '나를 알아보는구려!'
  if (state?.status === 'gave_up') return `나는 ${state.answer!.name}${josa(state.answer!.name)}라오.`
  const last = state?.attempts.at(-1)
  if (!last) return '내가 누군지 아시겠소?'
  return { hot: '거의 다 왔소!', mid: '제법 가깝소.', '': '한참 멀었소.' }[heat(last.rank)]
}

function Scene({ state }: { state: api.GameState | null }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const cv = canvas.current!
    const ro = new ResizeObserver(() => paintBg(cv))
    ro.observe(cv)
    return () => ro.disconnect()
  }, [])
  const a = state?.answer
  return (
    <>
      <div className="scene">
        <canvas ref={canvas} aria-hidden="true" />
        <img className="who" src={a ? portrait(a.id) : SHADOW} alt={a ? a.name : '오늘의 인물 그림자'} />
        <div className="say" aria-live="polite">{speech(state)}</div>
      </div>
      <div className="dan" />
    </>
  )
}

const NTH = ['첫째', '둘째', '셋째', '넷째', '다섯째']

function Hints({ state }: { state: api.GameState }) {
  return (
    <section className="leaf hints">
      <h2>실마리</h2>
      <ol className="h">
        {state.hints.map((h, i) => <li key={i}><b>{NTH[i]} 실마리</b>{h}</li>)}
        {state.hints.length < 5 && <li className="shut"><b>{NTH[state.hints.length]} 실마리</b>한 번 더 틀리면 일러 주리다</li>}
      </ol>
    </section>
  )
}

/** 소문내기 링크면 'share', 아니면 앞 사이트의 이름. 표시는 읽은 뒤 주소창에서 지운다. */
function cameFrom() {
  const shared = new URLSearchParams(location.search).get('from') === 'share'
  if (shared) history.replaceState(null, '', location.pathname)
  try {
    return shared ? 'share' : new URL(document.referrer).hostname
  } catch {
    return ''
  }
}

export function App() {
  const [state, setState] = useState<api.GameState | null>(null)
  const [error, setError] = useState('')
  const [message, setMessage] = useState('')
  const [busy, setBusy] = useState(false)
  const [all, setAll] = useState<api.Scored[] | null>(null)
  const [full, setFull] = useState(false)
  const [talk, setTalk] = useState(false)
  const rules = useRef<HTMLDialogElement>(null)

  const opened = useRef(false)

  const load = useCallback(async () => {
    setError('')
    try {
      const now = await api.today()
      setState(now)
      // 첫 응답이 쿠키를 만든 뒤에 적는다.
      if (!opened.current) api.note('open', now, cameFrom())
      opened.current = true
      setAll(null)
      setFull(false)
      setMessage('')
    } catch (e) {
      setError((e as Error).message)
    }
  }, [])
  useEffect(() => void load(), [load])

  /** 서버에 보내고 받은 상태로 바꾼다. 다른 탭에서 이미 끝냈거나(409) 이틀 지난 문제(400)면 새로 받는다. */
  async function act(run: () => Promise<api.GameState>, done: (s: api.GameState) => void) {
    if (busy) return false
    setBusy(true)
    setMessage('')
    try {
      const next = await run()
      setState(next)
      done(next)
      if (next.status !== 'playing' || next.round !== state?.round) {
        const calm = matchMedia('(prefers-reduced-motion:reduce)').matches
        scrollTo({ top: 0, behavior: calm ? 'auto' : 'smooth' })
      }
      return true
    } catch (e) {
      const { status, message } = e as api.ApiError
      if (status === 409 || status === 400) await load()
      setMessage(status === 0 || status >= 500 ? `${message} 다시 눌러 주시오.` : message)
      return false
    } finally {
      setBusy(false)
    }
  }

  const guess = (f: Name) =>
    act(() => api.guess(state!.date, state!.round, f.id), (s) => {
      const a = s.attempts.find((t) => t.figure_id === f.id)
      if (s.status === 'playing' && a?.rank != null) setMessage(`${f.name}: ${a.score.toFixed(1)}점, ${a.rank}위`)
    })

  const next = () =>
    act(() => api.today(state!.round + 1), (s) => {
      api.note('next', s)
      setAll(null)
      setFull(false)
    })

  async function toggleFull() {
    if (!full) api.note('ranking', state!)
    if (full || all) return setFull(!full)
    setMessage('')
    setBusy(true)
    try {
      setAll(await api.ranking(state!.date, state!.round))
      setFull(true)
    } catch (e) {
      setMessage((e as Error).message)
    }
    setBusy(false)
  }

  return (
    <>
      <header className="pad">
        <div className="wrap">
          <h1>뉘시오</h1>
          <p>{state && dayText(state.date)}</p>
          <button aria-haspopup="dialog" onClick={() => { api.note('notes', state ?? undefined); setTalk(true) }}><span className="wide">만든 이에게 </span>한마디</button>
          <button aria-haspopup="dialog" onClick={() => { api.note('rules', state ?? undefined); rules.current?.showModal() }}>노는 법</button>
        </div>
      </header>
      <Scene state={state} />
      <main className="pad">
        <div className="wrap">
          {error ? (
            <section className="leaf" role="alert">
              <h2>인물을 모셔 오지 못하였소</h2>
              <p>{error}</p>
              <button className="go" onClick={load}>다시 청하기</button>
            </section>
          ) : !state ? (
            <section className="leaf"><p role="status">인물을 모셔 오는 중이오.</p></section>
          ) : (
            <>
              {state.status === 'playing' ? (
                <GuessForm
                  key={`${state.date}/${state.round}`} round={state.round} streak={state.streak}
                  tried={new Set(state.attempts.map((a) => a.figure_id).filter((id) => byId.has(id)))}
                  left={Math.max(0, 5 - state.attempts.length)} busy={busy} message={message} onGuess={guess} onMessage={setMessage}
                  onGiveUp={() => void act(() => api.giveUp(state.date, state.round), () => {})}
                />
              ) : (
                <Done
                  key={`${state.date}/${state.round}`} state={state} full={full} busy={busy} message={message}
                  onToggleFull={toggleFull} onNext={() => void next()} onNewDay={load}
                />
              )}
              <Hints state={state} />
              <Tries state={state} all={full ? all : null} />
            </>
          )}
        </div>
      </main>
      <dialog className="leaf" id="rules" ref={rules} aria-labelledby="rt" onClick={(e) => {
        const b = e.currentTarget.getBoundingClientRect()
        const outside = e.clientX < b.left || e.clientX > b.right || e.clientY < b.top || e.clientY > b.bottom
        if (e.target === e.currentTarget && outside) e.currentTarget.close()
      }}>
        <h2 id="rt">이렇게 노는 것이오</h2>
        <ul>
          <li>날마다 우리 역사 속 인물 한 사람이 정체를 숨기고 찾아오오.</li>
          <li>이름을 대면 그 인물과 얼마나 닮았는지 100점 만점으로 일러 주오.</li>
          <li>틀릴 때마다 실마리를 하나씩 내어 주오.</li>
          <li>기회는 인물마다 다섯 번이오. 다 쓰거나 포기하면 정체를 밝히오.</li>
          <li>한 인물이 끝나면 곧바로 다음 인물에 도전할 수 있소. 내리 알아본 기록은 못 맞히면 끊기오.</li>
        </ul>
        <button className="go" onClick={() => rules.current?.close()}>알겠소</button>
      </dialog>
      {talk && <Messages onClose={() => setTalk(false)} />}
      <footer className="pad">
        <div className="wrap">
          <p>한국교육과정평가원·국사편찬위원회와 관계없이 한 개인이 만든 것이오.</p>
          <p>인물 이야기의 출처는 한국민족문화대백과사전 등이며, 정체가 밝혀지면 함께 적어 두오.</p>
        </div>
      </footer>
    </>
  )
}
