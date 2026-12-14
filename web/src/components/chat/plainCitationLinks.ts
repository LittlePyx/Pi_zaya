import type { CiteDetail } from './citationState'

const GROUP_MARKER = 'kb-reader-reference-group'

export function readerReferenceLabel(marker: string, title?: string) {
  return title === GROUP_MARKER ? marker : `[${marker}]`
}

export function resolvePlainCitationDetail(
  marker: string,
  byNum: Map<number, CiteDetail[]>,
): CiteDetail | null {
  const raw = String(marker || '').trim()
  const wantsInpaper = /^r/i.test(raw)
  const num = Number(raw.replace(/^r/i, ''))
  if (!Number.isFinite(num) || num <= 0) return null
  const candidates = byNum.get(num) || []
  if (candidates.length <= 0) return null
  if (wantsInpaper) {
    return candidates.find((detail) => detail.isInpaper) || (candidates.length === 1 ? candidates[0] : null)
  }
  if (candidates.length === 1) return candidates[0]
  const direct = candidates.filter((detail) => !detail.isInpaper)
  if (direct.length === 1) return direct[0]
  const inpaper = candidates.filter((detail) => detail.isInpaper)
  if (direct.length <= 0 && inpaper.length === 1) return inpaper[0]
  return null
}

function citationLinkMarkdownForToken(token: string, byNum: Map<number, CiteDetail[]>): { text: string; linked: boolean } {
  const raw = String(token || '').trim()
  if (!raw) return { text: '', linked: false }
  const detail = resolvePlainCitationDetail(raw, byNum)
  if (!detail?.anchor) return { text: `[${raw}]`, linked: false }
  return { text: `[${raw}](#${detail.anchor})`, linked: true }
}

function citationTokenNumber(token: string): number {
  const num = Number(String(token || '').trim().replace(/^r/i, ''))
  return Number.isFinite(num) ? num : 0
}

function citationTokenPrefix(token: string): string {
  return /^r/i.test(String(token || '').trim()) ? 'R' : ''
}

function expandPlainCitationBody(body: string, byNum: Map<number, CiteDetail[]>): { text: string; changed: boolean } {
  const rawBody = String(body || '')
  const tokens = Array.from(rawBody.matchAll(/[Rr]?\d{1,4}/g)).map((match) => ({
    raw: match[0],
    start: match.index ?? 0,
    end: (match.index ?? 0) + match[0].length,
  }))
  if (!tokens.length) return { text: rawBody, changed: false }

  const pieces: Array<{ text: string; linked: boolean }> = []
  for (let idx = 0; idx < tokens.length; idx += 1) {
    const token = tokens[idx]
    const next = tokens[idx + 1]

    const sep = next ? rawBody.slice(token.end, next.start) : ''
    const rangeSep = Boolean(next && /^\s*[-–—−]\s*$/.test(sep))
    const startNum = citationTokenNumber(token.raw)
    const endNum = next ? citationTokenNumber(next.raw) : 0
    const rangePrefix = citationTokenPrefix(token.raw) || (next ? citationTokenPrefix(next.raw) : '')
    const compatiblePrefix = !next || citationTokenPrefix(token.raw) === citationTokenPrefix(next.raw)
    const rangeLen = endNum - startNum + 1

    if (
      rangeSep
      && compatiblePrefix
      && startNum > 0
      && endNum >= startNum
      && rangeLen >= 2
      && rangeLen <= 64
    ) {
      for (let num = startNum; num <= endNum; num += 1) {
        const rendered = citationLinkMarkdownForToken(`${rangePrefix}${num}`, byNum)
        pieces.push(rendered)
      }
      idx += 1
      continue
    }

    const rendered = citationLinkMarkdownForToken(token.raw, byNum)
    pieces.push(rendered)
  }
  const linkedPieces = pieces.filter((piece) => piece.linked)
  if (!linkedPieces.length) return { text: rawBody, changed: false }
  return { text: linkedPieces.map((piece) => piece.text).join(''), changed: true }
}

export function linkifyPlainCitationSegment(segment: string, byNum: Map<number, CiteDetail[]>, reader = false): string {
  if (!segment || byNum.size <= 0 || !/\[[Rr]?\d/.test(segment)) return segment
  return segment.replace(
    /(!?)\[([Rr]?\d{1,4}(?:\s*[,，、;；\-–—−]\s*[Rr]?\d{1,4})*)\](?!\()/g,
    (match, imageBang: string, body: string, offset: number, full: string) => {
      if (imageBang) return match
      const prev = offset > 0 ? full[offset - 1] : ''
      if (prev === '[' || prev === '\\') return match
      // Keep individual links and the source punctuation on the reading
      // surface. Ranges still expand to keep intermediate entries accessible.
      if (reader && /[,，、;；]/.test(body) && !/[-–—−]/.test(body)) {
        let linked = false
        const grouped = body.replace(/[Rr]?\d{1,4}/g, token => {
          const detail = resolvePlainCitationDetail(token, byNum)
          if (!detail?.isInpaper || !detail.anchor) return token
          linked = true
          return `[${token}](#${detail.anchor} "${GROUP_MARKER}")`
        })
        if (linked) return '\\[' + grouped + '\\]'
      }
      const expanded = expandPlainCitationBody(body, byNum)
      return expanded.changed ? expanded.text : match
    },
  )
}
