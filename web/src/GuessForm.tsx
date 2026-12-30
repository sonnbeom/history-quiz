import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import { portrait, search, type Name } from './figures'

interface Props {
  tried: Set<string>
  /** 오늘 몇째 인물인지 */
  round: number
  /** 내리 알아본 수 */
  streak: number
  /** 남은 기회 */
  left: number
  busy: boolean
  message: string
  /** 저장까지 끝나면 true. 실패하면 입력한 이름을 지우지 않는다. */
  onGuess: (f: Name) => Promise<boolean>
  onMessage: (m: string) => void
  onGiveUp: () => void
}

export function GuessForm({ tried, round, streak, left, busy, message, onGuess, onMessage, onGiveUp }: Props) {
  const [text, setText] = useState('')
  const [open, setOpen] = useState(false)
  const [cur, setCur] = useState(0)
  const ask = useRef<HTMLDialogElement>(null)
  const form = useRef<HTMLFormElement>(null)
  const hits = search(text)
  const shown = open && hits.length > 0

  useEffect(() => {
    const away = (e: PointerEvent) => {
      if (!form.current?.contains(e.target as Node)) setOpen(false)
    }
    document.addEventListener('pointerdown', away)
    return () => document.removeEventListener('pointerdown', away)
  }, [])

  useEffect(() => {
    if (shown) document.getElementById(`opt${cur}`)?.scrollIntoView({ block: 'nearest' })
  }, [cur, shown])

  function type(v: string) {
    setText(v)
    setOpen(true)
    const first = search(v).findIndex((f) => !tried.has(f.id))
    setCur(Math.max(0, first))
  }

  async function send(f: Name | undefined) {
    if (busy || !text.trim()) return
    if (!f) return onMessage('명부에 없는 이름이오. 틀린 것으로 치지 않겠소.')
    if (tried.has(f.id)) return onMessage(`${f.name}: 이미 댄 이름이오.`)
    setOpen(false)
    if (await onGuess(f)) setText('')
  }

  function submit(e: FormEvent) {
    e.preventDefault()
    // 목록이 닫혀 있으면(전송 실패 뒤 다시 누르기 등) 이름이 정확히 같을 때만 낸다.
    const same = hits.find((f) => [f.name, ...f.aliases].some((n) => n.replace(/\s/g, '') === text.replace(/\s/g, '')))
    void send(shown ? hits[cur] : same)
  }

  function key(e: KeyboardEvent) {
    if (e.nativeEvent.isComposing) return
    if (e.key === 'Escape') setOpen(false)
    if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return
    e.preventDefault()
    if (!shown) return setOpen(true)
    setCur((cur + (e.key === 'ArrowDown' ? 1 : -1) + hits.length) % hits.length)
  }

  return (
    <section className="leaf" id="ask">
      <h2><label htmlFor="q">뉘신지 맞혀 보시오</label></h2>
      <p className="left">{round > 1 && `오늘의 ${round}번째 인물이오. `}{streak >= 2 && `내리 ${streak}명을 알아보았소. `}{left === 1 ? '마지막 기회요.' : `기회가 ${left}번 남았소.`}</p>
      <form ref={form} onSubmit={submit} autoComplete="off">
        <div className="row">
          <input
            id="q" placeholder="이름을 대시오" role="combobox" aria-autocomplete="list" aria-controls="list"
            aria-expanded={shown} aria-activedescendant={shown ? `opt${cur}` : undefined}
            value={text} onChange={(e) => type(e.target.value)} onKeyDown={key}
          />
          <button className="go" disabled={busy}>이 사람이오</button>
        </div>
        <ul id="list" role="listbox" aria-label="인물" hidden={!shown}>
          {shown && hits.map((f, i) => (
            <li
              key={f.id} id={`opt${i}`} role="option" aria-selected={i === cur} aria-disabled={tried.has(f.id)}
              onMouseDown={(e) => e.preventDefault()} onClick={() => void send(f)}
            >
              <img className="face" src={portrait(f.id)} alt="" />
              <span>{f.name} <small>{tried.has(f.id) ? '이미 대었소' : f.aliases.join(', ')}</small></span>
            </li>
          ))}
        </ul>
      </form>
      <div className="foot">
        <p id="msg" role="status">{message}</p>
        <button aria-haspopup="dialog" disabled={busy} onClick={() => ask.current?.showModal()}>포기</button>
      </div>
      <dialog className="leaf pop ask" ref={ask} aria-labelledby="gt">
        <h2 id="gt">기브업하겠소?</h2>
        <p>포기하면 정체를 밝히고, 다음 인물로 넘어갈 수 있소.{streak > 0 && ` 내리 알아본 ${streak}명의 기록은 끊기오.`}</p>
        <div className="row">
          {/* 창이 열리면 첫 버튼이 선택되므로, 엔터를 잘못 눌러도 포기되지 않게 앞에 둔다. */}
          <button onClick={() => ask.current?.close()}>더 풀겠소</button>
          <button className="go" onClick={() => { ask.current?.close(); onGiveUp() }}>그리하겠소</button>
        </div>
      </dialog>
    </section>
  )
}
