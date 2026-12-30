import type { GameState } from './api'
import { portrait, SHADOW } from './figures'
import { about, bestRank, dayText } from './format'

// 정답 카드 이미지. 배치 숫자는 확정 시안과 같다.
const W = 720
const SCALE = 2
const TITLE = '"Yeon Sung","Batang",serif'
const BODY = '"IBM Plex Sans KR","Malgun Gothic",sans-serif'
const INK = '#1b1d24'
const SOFT = '#565b68'
const RED = '#c8321f'
const PAPER = '#f8f6ee'

export async function makeCard(state: GameState, hide: boolean): Promise<Blob> {
  const a = state.answer!
  const canvas = document.createElement('canvas')
  const x = canvas.getContext('2d')!
  const result = state.status === 'solved' ? `${state.attempts.length}번 만에 알아봄` : '못 알아봄'
  const when = dayText(state.date) + (state.round > 1 ? ` · ${state.round}번째 인물` : '')
  const bullets = hide ? ['내가 누군지 아시겠소?'] : a.achievements

  // 한글 웹폰트는 글자 묶음별로 받아 오므로 쓸 글자를 미리 불러 둔다.
  const used = [a.name, about(a), ...bullets, result, when, '뉘시오댄이름명으뜸순위없음?0123456789'].join('')
  await Promise.all([`400 60px ${TITLE}`, `400 22px ${BODY}`, `700 40px ${BODY}`].map((f) => document.fonts.load(f, used))).catch(() => {})
  const img = new Image()
  img.src = hide ? SHADOW : portrait(a.id)
  await img.decode()

  const wrap = (s: string, width: number) => {
    const out: string[] = []
    let line = ''
    for (const word of s.split(' ')) {
      const next = line ? line + ' ' + word : word
      if (line && x.measureText(next).width > width) {
        out.push(line)
        line = word
      } else line = next
    }
    return [...out, line]
  }
  x.font = `400 22px ${BODY}`
  const lines = bullets.map((t) => wrap(t, W - 136))
  const H = 446 + lines.flat().length * 33 + lines.length * 8 + 74

  canvas.width = W * SCALE
  canvas.height = H * SCALE
  x.scale(SCALE, SCALE)
  const text = (s: string, X: number, Y: number, font: string, color = INK, align: CanvasTextAlign = 'left') => {
    x.font = font
    x.fillStyle = color
    x.textAlign = align
    x.fillText(s, X, Y)
  }
  const box = (color: string, X: number, Y: number, w: number, h: number) => {
    x.fillStyle = color
    x.fillRect(X, Y, w, h)
  }

  box(INK, 0, 0, W, H)
  box(PAPER, 6, 6, W - 12, H - 12)
  x.strokeStyle = INK
  x.lineWidth = 2
  x.strokeRect(15, 15, W - 30, H - 30)
  box('#2e568e', 44, 44, 264, 264)
  x.imageSmoothingEnabled = false
  x.drawImage(img, 48, 48, 256, 256)
  x.lineWidth = 4
  x.strokeRect(44, 44, 264, 264)

  text(hide ? '???' : a.name, 340, 122, `400 ${!hide && a.name.length > 6 ? 44 : 64}px ${TITLE}`)
  x.font = `400 21px ${BODY}`
  if (!hide) wrap(about(a), W - 384).slice(0, 3).forEach((l, i) => text(l, 340, 164 + i * 30, `400 21px ${BODY}`, SOFT))
  text(result, 340, 296, `700 38px ${BODY}`, RED)

  box(INK, 44, 334, W - 88, 2)
  text('댄 이름', 44, 376, `400 20px ${BODY}`, SOFT)
  text(`${state.attempts.length}명`, 122, 377, `700 27px ${BODY}`)
  text('으뜸 순위', 340, 376, `400 20px ${BODY}`, SOFT)
  text(bestRank(state), 436, 377, `700 27px ${BODY}`)
  box(INK, 44, 400, W - 88, 2)

  let y = 444
  for (const bullet of lines) {
    box(RED, 46, y - 12, 8, 8)
    for (const l of bullet) {
      text(l, 68, y, `400 22px ${BODY}`)
      y += 33
    }
    y += 8
  }
  text('뉘시오', 44, H - 40, `400 32px ${TITLE}`)
  text(when, W - 44, H - 42, `400 20px ${BODY}`, SOFT, 'right')

  return new Promise((ok, no) => canvas.toBlob((b) => (b ? ok(b) : no(new Error('toBlob'))), 'image/png'))
}

export function download(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = name
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 10_000)
}
