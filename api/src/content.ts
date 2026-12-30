import figuresJson from '../../content/figures.json'
import hintsJson from '../../content/hints.json'
import scoresJson from '../../ml/scores.json'
import type { Answer, Scored } from './types'

type Figure = Answer
const figures = new Map((figuresJson as unknown as Figure[]).map((f) => [f.id, f]))
const hints = hintsJson as Record<string, { level: number; text: string }[]>
const scores = scoresJson as { ids: string[]; scores: number[][] }
const column = new Map(scores.ids.map((id, i) => [id, i]))

export const figureIds = scores.ids
export const isFigure = (id: unknown): id is string => typeof id === 'string' && column.has(id)

const squash = (s: string) => s.replace(/\(.*?\)/g, '').replace(/[^\p{L}\p{N}]/gu, '')
const everyName = [...figures.values()].flatMap((f) => [f.name, ...f.aliases]).map(squash).filter((n) => n.length >= 2)

/** 명부에 있는 이름이나 별칭이 들어 있는지. 사이에 띄어쓰기나 기호를 넣어도 찾는다. */
export function mentionsFigure(text: string) {
  const t = text.replace(/[^\p{L}\p{N}]/gu, '')
  return everyName.some((n) => t.includes(n))
}

export function hintTexts(answerId: string): string[] {
  return [...hints[answerId]!].sort((a, b) => a.level - b.level).map((h) => h.text)
}

/** 정답과 나머지 인물의 점수·순위. 정답은 순위에서 빼고, 동점은 같은 순위다. */
export function rankAll(answerId: string): Scored[] {
  const row = scores.scores[column.get(answerId)!]!
  const wrong = row.filter((_, i) => scores.ids[i] !== answerId)
  return scores.ids
    .map((id, i) => ({
      figure_id: id,
      score: row[i]!,
      rank: id === answerId ? null : wrong.filter((s) => s > row[i]!).length + 1,
    }))
    .sort((a, b) => b.score - a.score)
}

/** 업적에 섞여 있는 "활동 시기는 …로 잡았다" 같은 편집 메모는 화면에 내보내지 않는다. */
const isEditorNote = (s: string) => /(활동 (시기|기간)|시작은 비워).*잡았다\.$/.test(s)

export function answerOf(id: string): Answer {
  const f = figures.get(id)!
  return {
    id: f.id,
    name: f.name,
    aliases: f.aliases,
    state: f.state,
    era: f.era,
    active_period: f.active_period,
    achievements: f.achievements
      .map((a) => a.split(/(?<=다\.)\s+/).filter((s) => !isEditorNote(s)).join(' '))
      .filter(Boolean),
    sources: f.sources,
  }
}
