import { useEffect, useState } from 'react'
import { note as record, rate, type GameState, type Level } from './api'
import { download, makeCard } from './card'
import { about, bestRank, dayText, kstToday, shareText } from './format'

const LEVELS: [Level, string][] = [['easy', '쉬웠소'], ['fit', '알맞소'], ['hard', '어려웠소']]

function Rate({ state }: { state: GameState }) {
  const [mine, setMine] = useState(state.rating ?? null)
  const [note, setNote] = useState('')
  const [busy, setBusy] = useState(false)
  async function pick(level: Level) {
    if (busy || level === mine) return
    setBusy(true)
    try {
      await rate(state.date, state.round, level)
      setMine(level)
      setNote('일러 주어 고맙소.')
    } catch {
      setNote('답을 받지 못하였소. 다시 눌러 주시오.')
    }
    setBusy(false)
  }
  return (
    <div className="rate" role="group" aria-labelledby="rate">
      <b id="rate">이 인물, 맞히기 어떠했소?</b>
      <div className="row">{LEVELS.map(([level, label]) => <button key={level} aria-pressed={mine === level} onClick={() => void pick(level)}>{label}</button>)}</div>
      <p role="status">{note}</p>
    </div>
  )
}

interface Props {
  state: GameState
  full: boolean
  busy: boolean
  message: string
  onToggleFull: () => void
  /** 그날의 다음 인물 */
  onNext: () => void
  /** 새날의 첫 인물 */
  onNewDay: () => void
}

export function Done({ state, full, busy, message, onToggleFull, onNext, onNewDay }: Props) {
  const a = state.answer!
  const [hide, setHide] = useState(true)
  const [note, setNote] = useState('')
  const [saving, setSaving] = useState(false)
  const [, tick] = useState(0)
  useEffect(() => {
    const t = setInterval(() => tick((n) => n + 1), 15_000)
    return () => clearInterval(t)
  }, [])
  const solved = state.status === 'solved'
  const over = kstToday() !== state.date

  async function save() {
    record('save', state)
    setSaving(true)
    setNote('그림을 그리는 중이오.')
    try {
      download(await makeCard(state, hide), `뉘시오_${state.date}${state.round > 1 ? `_${state.round}` : ''}.png`)
      setNote('그림을 간직하였소.')
    } catch {
      setNote('그림을 간직하지 못하였소.')
    }
    setSaving(false)
  }

  /** 정답은 넣지 않는다. 공유 창이 없는 브라우저(PC, 일부 앱 안 화면)에서는 글을 복사한다. */
  async function share() {
    record('share', state)
    const text = shareText(state)
    const url = `${location.origin}/?from=share` // 이 링크로 온 사람을 센다(App.tsx cameFrom)
    try {
      if (navigator.share) return await navigator.share({ text, url })
    } catch (e) {
      if ((e as Error).name === 'AbortError') return // 사용자가 공유 창을 닫음
    }
    try {
      await navigator.clipboard.writeText(`${text}\n${url}`)
      setNote('글을 베껴 두었소. 벗에게 붙여 넣어 보내시오.')
    } catch {
      setNote('소문을 내지 못하였소.')
    }
  }

  return (
    <section className="leaf" id="done">
      <h2>{a.name}</h2>
      <p className="sub">{about(a)}</p>
      {state.streak >= 2 && <p className="streak">내리 {state.streak}명을 알아보았소!</p>}
      <dl>
        <div><dt>{solved ? '알아본 때' : '댄 이름'}</dt><dd>{state.attempts.length}번{solved && '째'}</dd></div>
        <div><dt>으뜸 순위</dt><dd>{bestRank(state)}</dd></div>
        <div><dt>오늘 알아본 이</dt><dd>{state.solved}명</dd></div>
      </dl>
      <Rate state={state} />
      <ul>{a.achievements.map((t) => <li key={t}>{t}</li>)}</ul>
      <p className="src">
        출처: {a.sources.map((s, i) => <span key={s.url}>{i > 0 && ', '}<a href={s.url} target="_blank" rel="noopener noreferrer" onClick={() => record('source', state)}>{s.title}</a></span>)}
      </p>
      <div className="under">
        {over
          ? <button className="go" onClick={onNewDay}>{dayText(kstToday())} 인물 만나기</button>
          : <button className="go" disabled={busy} onClick={onNext}>다음 인물에 도전하기</button>}
        <button disabled={busy} onClick={onToggleFull}>{full ? '댄 이름만 보기' : '모든 순위 보기'}</button>
        <button onClick={share}>소문내기</button>
        <button disabled={saving} onClick={save}>그림 간직하기</button>
        <label className="ck"><input type="checkbox" checked={hide} onChange={(e) => setHide(e.target.checked)} />그림에 정체 숨기기</label>
        <p role="status">{message || note}</p>
      </div>
    </section>
  )
}
