import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import { portrait, search, type Name } from './figures'

interface Props {
  tried: Set<string>
  busy: boolean
  message: string
  /** 저장까지 끝나면 true. 실패하면 입력한 이름을 지우지 않는다. */
  onGuess: (f: Name) => Promise<boolean>
  onMessage: (m: string) => void
}

export function GuessForm({ tried, busy, message, onGuess, onMessage }: Props) {
  const [text, setText] = useState('')
  const [open, setOpen] = useState(false)
  const [cur, setCur] = useState(0)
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
    if (!f) return onMessage('인물 목록에 없는 이름입니다. 시도로 세지 않습니다.')
    if (tried.has(f.id)) return onMessage(`${f.name}: 이미 낸 이름입니다.`)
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
      <h2><label htmlFor="q">누구일까요?</label></h2>
      <form ref={form} onSubmit={submit} autoComplete="off">
        <div className="row">
          <input
            id="q" placeholder="인물 이름" role="combobox" aria-autocomplete="list" aria-controls="list"
            aria-expanded={shown} aria-activedescendant={shown ? `opt${cur}` : undefined}
            value={text} onChange={(e) => type(e.target.value)} onKeyDown={key}
          />
          <button className="go" disabled={busy}>맞히기</button>
        </div>
        <ul id="list" role="listbox" aria-label="인물" hidden={!shown}>
          {shown && hits.map((f, i) => (
            <li
              key={f.id} id={`opt${i}`} role="option" aria-selected={i === cur} aria-disabled={tried.has(f.id)}
              onMouseDown={(e) => e.preventDefault()} onClick={() => void send(f)}
            >
              <img className="face" src={portrait(f.id)} alt="" />
              <span>{f.name} <small>{tried.has(f.id) ? '이미 냈습니다' : f.aliases.join(', ')}</small></span>
            </li>
          ))}
        </ul>
      </form>
      <p id="msg" role="status">{message}</p>
    </section>
  )
}
