import { useEffect, useState } from 'react'
import type { GameState } from './api'
import { download, makeCard } from './card'
import { about, bestRank, dayText, kstToday, untilMidnight } from './format'

interface Props {
  state: GameState
  full: boolean
  busy: boolean
  onToggleFull: () => void
  onNext: () => void
}

export function Done({ state, full, busy, onToggleFull, onNext }: Props) {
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
    setSaving(true)
    setNote('이미지를 만드는 중입니다.')
    try {
      download(await makeCard(state, hide), `뉘시오_${state.date}.png`)
      setNote('저장했습니다.')
    } catch {
      setNote('이미지를 저장하지 못했습니다.')
    }
    setSaving(false)
  }

  return (
    <section className="leaf" id="done">
      <h2>{a.name}</h2>
      <p className="sub">{about(a)}</p>
      <dl>
        <div><dt>{solved ? '맞힌 시도' : '낸 이름'}</dt><dd>{state.attempts.length}번{solved && '째'}</dd></div>
        <div><dt>최고 순위</dt><dd>{bestRank(state)}</dd></div>
        <div><dt>다음 문제{!over && '까지'}</dt><dd>{over ? '나왔소' : untilMidnight()}</dd></div>
      </dl>
      <ul>{a.achievements.map((t) => <li key={t}>{t}</li>)}</ul>
      <p className="src">
        출처: {a.sources.map((s, i) => <span key={s.url}>{i > 0 && ', '}<a href={s.url} target="_blank" rel="noopener noreferrer">{s.title}</a></span>)}
      </p>
      <div className="under">
        {over && <button className="go" onClick={onNext}>{dayText(kstToday())} 문제 풀기</button>}
        <button className={over ? undefined : 'go'} disabled={busy} onClick={onToggleFull}>{full ? '낸 이름만 보기' : '전체 순위 보기'}</button>
        <button disabled={saving} onClick={save}>이미지 저장</button>
        <label className="ck"><input type="checkbox" checked={hide} onChange={(e) => setHide(e.target.checked)} />정답 숨기기</label>
        <p role="status">{note}</p>
      </div>
    </section>
  )
}
