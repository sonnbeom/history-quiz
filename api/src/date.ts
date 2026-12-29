const DAY = 86_400_000
const KST = 9 * 3_600_000

/** 한국 시간 날짜 'YYYY-MM-DD'. offset은 며칠 뒤인지. */
export const kstDate = (offset = 0, now = Date.now()) =>
  new Date(now + KST + offset * DAY).toISOString().slice(0, 10)

/** 자정을 넘겨도 풀던 문제를 끝낼 수 있게 어제까지 받는다. */
export const isOpenDate = (date: unknown): date is string =>
  date === kstDate() || date === kstDate(-1)
