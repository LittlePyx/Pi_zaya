import type { ReaderDocBlock } from '../../../api/references'
import { mixedEquationProseMatches, readerNodeLineRange, readerNodeText } from './readerAstIdentity'

export interface ReaderAnchorToken {
  anchorId: string
  blockId?: string
  kind: string
  headingPath?: string
  text?: string
  number?: number
  mixedEquationProse?: boolean
}

export interface ReaderBlockResolver {
  pick: (node: unknown, kinds: string[]) => ReaderAnchorToken | null
}

export function normalizeReaderAnchorKind(input: string): string {
  const raw = String(input || '').trim().toLowerCase()
  if (!raw) return 'paragraph'
  if (raw === 'equation') return 'equation'
  if (raw === 'list_item' || raw === 'list-item' || raw === 'li') return 'list_item'
  if (raw === 'blockquote' || raw === 'quote') return 'blockquote'
  if (raw === 'code' || raw === 'pre') return 'code'
  if (raw === 'table') return 'table'
  if (raw === 'heading' || /^h[1-6]$/.test(raw)) return 'heading'
  if (raw === 'paragraph' || raw === 'p') return 'paragraph'
  return raw
}

// Keep the text features with this document only. Previously both strings
// were tokenized for every pair, and again for line-based disambiguation.
function textFeatures(value: string) {
  const lower = value.toLowerCase()
  const normal = lower.replace(/\\[a-z]+/g, ' ').replace(/[^a-z0-9\u3400-\u9fff]+/g, ' ').replace(/\s+/g, ' ').trim()
  const words = lower.match(/[a-z][a-z0-9+_-]{1,}|[+-]?(?:\d+(?:\.\d+)?|\.\d+)/g) || []
  const counts = new Map<string, number>()
  for (const token of words) counts.set(token, (counts.get(token) || 0) + 1)
  return { normal, counts, total: words.length }
}

type TextFeatures = Pick<ReturnType<typeof textFeatures>, 'normal' | 'total'>

// Count the same multiset overlap as a pairwise comparison. A posting stores
// alternating block slots and frequencies. Repeated words contribute at most
// min(query frequency, block frequency), even across identical paragraphs.
function createWordIndex(size: number) {
  const postings = new Map<string, number[]>()
  return {
    add(text: string, slot: number): TextFeatures {
      const { normal, counts, total } = textFeatures(text)
      if (normal && total >= 4) {
        for (const [word, count] of counts) {
          const hits = postings.get(word)
          if (hits) hits.push(slot, count)
          else postings.set(word, [slot, count])
        }
      }
      return { normal, total }
    },
    overlap(query: ReturnType<typeof textFeatures>) {
      const shared = new Uint32Array(size)
      if (query.normal && query.total >= 4) {
        for (const [word, count] of query.counts) {
          const hits = postings.get(word)
          if (!hits) continue
          for (let i = 0; i < hits.length; i += 2) shared[hits[i]] += Math.min(count, hits[i + 1])
        }
      }
      return shared
    },
  }
}

export function createReaderBlockResolver(readerBlocks: ReaderDocBlock[] | undefined): ReaderBlockResolver | null {
  const rows = Array.isArray(readerBlocks) ? readerBlocks : []
  if (rows.length <= 0) return null
  const index = createWordIndex(rows.length)
  const list = rows
    .map((row, slot) => {
      const anchorId = String(row?.anchor_id || '').trim()
      const blockId = String(row?.block_id || '').trim()
      const kind = normalizeReaderAnchorKind(String(row?.kind || 'paragraph'))
      const lineStart = Number(row?.line_start || 0)
      const lineEndRaw = Number(row?.line_end || 0)
      const lineEnd = Number.isFinite(lineEndRaw) && lineEndRaw > 0 ? Math.max(lineStart, lineEndRaw) : lineStart
      if ((!anchorId && !blockId) || !Number.isFinite(lineStart) || lineStart <= 0) return null
      const text = String(row?.text || row?.raw_text || '').replace(/\s+/g, ' ').trim() || undefined
      return {
        slot,
        features: text ? index.add(text, slot) : undefined,
        token: {
          anchorId,
          blockId: blockId || undefined,
          kind,
          headingPath: String(row?.heading_path || '').trim() || undefined,
          text,
          number: Number.isFinite(Number(row?.number || 0)) ? Math.floor(Number(row?.number || 0)) : undefined,
        },
        kind,
        rawSource: String(row?.raw_text || row?.text || ''),
        lineStart: Math.floor(lineStart),
        lineEnd: Math.floor(lineEnd),
        span: Math.max(1, Math.floor(lineEnd - lineStart + 1)),
      }
    })
    .filter((item): item is NonNullable<typeof item> => Boolean(item))
  if (list.length <= 0) return null

  const byKind = new Map<string, typeof list>()
  for (const item of list) {
    const group = byKind.get(item.kind)
    if (group) group.push(item)
    else byKind.set(item.kind, [item])
  }
  const equations = byKind.get('equation') || []
  return {
    pick: (node, kinds) => {
      const normalized = (kinds || []).map(normalizeReaderAnchorKind)
      const preferred = new Set(normalized)
      const range = readerNodeLineRange(node)
      const mixed = range && preferred.has('paragraph')
        ? equations.filter(item => mixedEquationProseMatches(node, item, range))
        : []
      if (mixed.length === 1) return { ...mixed[0].token, kind: 'paragraph', mixedEquationProse: true }

      // Preserve source order, including ties between different block kinds.
      const options = preferred.size === 1
        ? byKind.get(normalized[0]) || []
        : preferred.size ? list.filter(item => preferred.has(item.kind)) : list
      const visible = readerNodeText(node)
      const query = visible ? textFeatures(visible) : null
      let shared: Uint32Array | undefined
      function score(item: (typeof list)[number]) {
        if (!query || !item.features) return null
        const a = query.normal
        const b = item.features.normal
        if (!a || !b) return 0
        if (a === b) return 1
        if (Math.min(a.length, b.length) >= 12 && (a.length < b.length ? b.includes(a) : a.includes(b))) return 0.92
        if (Math.min(query.total, item.features.total) < 4) return 0
        shared ??= index.overlap(query)
        return (2 * shared[item.slot]) / (query.total + item.features.total)
      }

      let bestLine: (typeof list)[number] | null = null
      let lineScore = Number.NEGATIVE_INFINITY
      if (range) {
        for (const item of options) {
          const overlap = Math.min(range.end, item.lineEnd) - Math.max(range.start, item.lineStart) + 1
          if (overlap <= 0) continue
          let weight = (3.2 * overlap) - (0.02 * item.span)
          if (preferred.has(item.kind)) weight += 2.8
          if (item.kind === 'equation' && preferred.has('equation')) weight += 0.6
          if (weight <= lineScore) continue
          const similarity = score(item)
          if (similarity !== null && similarity < 0.12) continue
          bestLine = item
          lineScore = weight
        }
      }
      // An exact line winner has the maximum text score. A unique match
      // would choose this block, and an ambiguous one falls back to it too.
      if (!query || (query.normal && query.normal === bestLine?.features?.normal)) return bestLine?.token ?? null

      let bestText: ReaderAnchorToken | null = null
      let first = -1
      let second = -1
      for (const item of options) {
        const similarity = score(item)
        if (similarity === null) continue
        if (similarity > first) {
          second = first
          first = similarity
          bestText = item.token
        } else if (similarity > second) {
          second = similarity
        }
      }
      // Reader-only formatting can move lines. Ties still require actual overlap.
      return first >= 0.58 && first - second >= 0.08 ? bestText : bestLine?.token ?? null
    },
  }
}
