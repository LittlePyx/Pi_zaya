import type { ReaderCitationRecord } from '../../../api/references'
import type { CiteDetail } from '../citationState'

export interface ReaderCitation extends CiteDetail {
  scopeLine?: number
  syntheticNumber?: boolean
}

export function readerCitation(detail: CiteDetail, raw: ReaderCitationRecord): ReaderCitation {
  const start = Number(raw.reference_scope_line)
  return {
    ...detail,
    scopeLine: Number.isSafeInteger(start) && start > 0 ? start : undefined,
    syntheticNumber: raw.synthetic_reference_number === true,
  }
}

export function buildCitationNumberMap(citeDetails: ReaderCitation[]): Map<number, CiteDetail[]> {
  const byNum = new Map<number, CiteDetail[]>()
  for (const detail of citeDetails) {
    const anchor = String(detail.anchor || '').trim()
    if (!anchor || detail.syntheticNumber) continue
    const nums = new Set<number>()
    const primary = Number(detail.num || 0)
    if (Number.isFinite(primary) && primary > 0) nums.add(primary)
    if (Array.isArray(detail.linkedNums)) {
      for (const raw of detail.linkedNums) {
        const num = Number(raw || 0)
        if (Number.isFinite(num) && num > 0) nums.add(num)
      }
    }
    for (const num of nums) {
      const list = byNum.get(num) || []
      list.push(detail)
      byNum.set(num, list)
    }
  }
  return byNum
}

export function firstReferenceEntryDetail(text: string, byNum: Map<number, CiteDetail[]>): CiteDetail | null {
  if (byNum.size <= 0) return null
  const match = String(text || '').trim().match(/^\[?\s*(\d{1,4})\s*\]?/)
  const num = Number(match?.[1] || 0)
  if (!Number.isFinite(num) || num <= 0) return null
  const candidates = byNum.get(num) || []
  if (!candidates.length) return null
  if (candidates.length === 1 && !(candidates[0] as ReaderCitation).scopeLine) return candidates[0]
  // Identical ordinal labels may occur again in a supplement. Match the
  // actual bibliography entry and never pick the first paper by default.
  const words = (s: string) => s.normalize('NFKC').toLowerCase().replace(/[^\p{L}\p{N}]/gu, '')
  const printed = words(text)
  const matches = candidates.filter((detail) => {
    const label = words(detail.raw || detail.citeFmt || '')
    return label.length >= 12 && (printed.startsWith(label) || label.startsWith(printed))
  })
  return printed.length >= 12 && matches.length === 1 ? matches[0] : null
}

/** Split before normalization so the API's source-line numbers stay valid. */
export function renderReaderCitations(
  text: string,
  details: ReaderCitation[],
  normalize: (value: string) => string,
  linkify: (part: string, details: ReaderCitation[]) => string,
): string {
  if (!details.some((item) => item.scopeLine)) return linkify(normalize(text), details)
  const lines = text.split(/\r\n?|\n/)
  const groups = new Map<number, ReaderCitation[]>()
  for (const item of details) {
    const start = item.scopeLine
    if (!start || start > lines.length) continue
    const group = groups.get(start) || []
    group.push(item)
    groups.set(start, group)
  }
  const starts = Array.from(groups.keys()).sort((a, b) => a - b)
  if (starts[0] !== 1 || starts.some((n) => n > 1 && !/^#{1,6}\s+/.test(lines[n - 1]))) {
    return normalize(text)
  }
  return starts.map((n, i) => {
    const next = starts[i + 1] || lines.length + 1
    const part = normalize(lines.slice(n - 1, next - 1).join('\n'))
    return linkify(part, groups.get(n) || [])
  }).join('\n')
}
