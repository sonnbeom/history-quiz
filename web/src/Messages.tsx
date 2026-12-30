import { useEffect, useRef, useState, type FormEvent } from 'react'
import * as api from './api'
import { dayText, kstToday } from './format'

/** 만든 이에게 한마디. 창이 열릴 때마다 새로 그려서 글을 다시 받는다. */
export function Messages({ onClose }: { onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [nickname, setNickname] = useState('')
  const [body, setBody] = useState('')
  const [secret, setSecret] = useState(false)
  const [busy, setBusy] = useState(false)
  const [note, setNote] = useState('')
  const [shown, setShown] = useState<api.MessagePage | null>(null)
  /** 불러오지 못한 쪽 */
  const [failed, setFailed] = useState(0)
  const heading = useRef<HTMLHeadingElement>(null)

  async function load(page: number) {
    try {
      setShown(await api.messages(page))
      setFailed(0)
    } catch {
      setFailed(page)
    }
  }
  async function turn(page: number) {
    await load(page)
    heading.current?.scrollIntoView({ block: 'start' })
  }
  useEffect(() => {
    if (!dialog.current!.open) dialog.current!.showModal()
    void load(1)
  }, [])

  async function submit(e: FormEvent) {
    e.preventDefault()
    if (busy) return
    if (!body.trim()) return setNote('한마디를 적어 주시오.')
    setBusy(true)
    setNote('')
    try {
      const { show_from } = await api.sendMessage(nickname, body, !secret)
      setBody('')
      setNote(secret ? '만든 이에게만 전하였소. 고맙소.'
        : show_from > kstToday() ? '잘 받았소. 인물 이름이 들어 있어 내일부터 남에게 보이오.' : '잘 받았소. 고맙소.')
      await load(1)
    } catch (err) {
      setNote((err as Error).message)
    }
    setBusy(false)
  }

  return (
    <dialog className="leaf pop" ref={dialog} aria-labelledby="mt" onClose={onClose}>
      <h2 id="mt">만든 이에게 한마디</h2>
      <form className="say-form" onSubmit={submit} autoComplete="off">
        <label htmlFor="mn">별명</label>
        <input id="mn" maxLength={12} placeholder="안 적어도 되오" value={nickname} onChange={(e) => setNickname(e.target.value)} />
        <label htmlFor="mb">한마디</label>
        <textarea id="mb" rows={3} maxLength={300} placeholder="재미있던 점, 고칠 점, 무엇이든 좋소" value={body} onChange={(e) => setBody(e.target.value)} />
        <label className="ck"><input type="checkbox" checked={secret} onChange={(e) => setSecret(e.target.checked)} />만든 이만 보기</label>
        <div className="row">
          <button className="go" disabled={busy}>보내기</button>
          <button type="button" onClick={() => dialog.current?.close()}>닫기</button>
        </div>
        <p role="status">{note}</p>
      </form>
      <h3 ref={heading}>벗님들이 남긴 한마디</h3>
      {!shown ? !failed && <p>불러오는 중이오.</p>
        : !shown.messages.length ? <p>아직 남긴 이가 없소. 첫 한마디를 남겨 주시오.</p>
        : (
          <ul className="notes">
            {shown.messages.map((m) => <li key={m.id}><b>{m.nickname}</b> <small>{dayText(m.date)}</small><p>{m.body}</p></li>)}
          </ul>
        )}
      {failed > 0 && <p role="alert">글을 불러오지 못하였소. <button onClick={() => void load(failed)}>다시 청하기</button></p>}
      {shown && shown.pages > 1 && (
        <nav className="pages" aria-label="한마디 쪽">
          <button disabled={shown.page === 1} onClick={() => void turn(shown.page - 1)}>이전</button>
          <span aria-live="polite">{shown.page} / {shown.pages}쪽</span>
          <button disabled={shown.page === shown.pages} onClick={() => void turn(shown.page + 1)}>다음</button>
        </nav>
      )}
    </dialog>
  )
}
