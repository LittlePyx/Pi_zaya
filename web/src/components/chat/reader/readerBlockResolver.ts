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

type TextFeatures = ReturnType<typeof textFeatures>

function matchScore(left: TextFeatures, right: TextFeatures): number {
  const a = left.normal
  const b = right.normal
  if (!a || !b) return 0
  if (a === b) return 1
  if (Math.min(a.length, b.length) >= 12 && (a.length < b.length ? b.includes(a) : a.includes(b))) return 0.92
  if (Math.min(left.total, right.total) < 4) return 0
  const [smaller, larger] = left.counts.size < right.counts.size ? [left, right] : [right, left]
  let shared = 0
  for (const [token, count] of smaller.counts) shared += Math.min(count, larger.counts.get(token) || 0)
  return (2 * shared) / (left.total + right.total)
}

export function createReaderBlockResolver(readerBlocks: ReaderDocBlock[] | undefined): ReaderBlockResolver | null {
  const rows = Array.isArray(readerBlocks) ? readerBlocks : []
  if (rows.length <= 0) return null
  const list = rows
    .map((row) => {
      const anchorId = String(row?.anchor_id || '').trim()
      const blockId = String(row?.block_id || '').trim()
      const kind = normalizeReaderAnchorKind(String(row?.kind || 'paragraph'))
      const lineStart = Number(row?.line_start || 0)
      const lineEndRaw = Number(row?.line_end || 0)
      const lineEnd = Number.isFinite(lineEndRaw) && lineEndRaw > 0 ? Math.max(lineStart, lineEndRaw) : lineStart
      if ((!anchorId && !blockId) || !Number.isFinite(lineStart) || lineStart <= 0) return null
      const text = String(row?.text || row?.raw_text || '').replace(/\s+/g, ' ').trim() || undefined
      return {
        features: text ? textFeatures(text) : undefined,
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

  const equations = list.filter(item => item.kind === 'equation')
  return {
    pick: (node, kinds) => {
      const preferred = new Set((kinds || []).map(normalizeReaderAnchorKind))
      const mixed = preferred.has('paragraph') ? equations.filter(item => mixedEquationProseMatches(node, item)) : []
      if (mixed.length === 1) return { ...mixed[0].token, kind: 'paragraph', mixedEquationProse: true }

      const range = readerNodeLineRange(node)
      const visible = readerNodeText(node)
      const query = visible ? textFeatures(visible) : null
      let bestText: ReaderAnchorToken | null = null
      let first = -1
      let second = -1
      let bestLine: ReaderAnchorToken | null = null
      let lineScore = Number.NEGATIVE_INFINITY
      for (const item of list) {
        if (preferred.size && !preferred.has(item.kind)) continue
        if (query && item.features) {
          const score = matchScore(query, item.features)
          if (score > first) {
            second = first
            first = score
            bestText = item.token
          } else if (score > second) {
            second = score
          }
          if (score < 0.12) continue
        }
        if (!range) continue
        const overlap = Math.min(range.end, item.lineEnd) - Math.max(range.start, item.lineStart) + 1
        if (overlap <= 0) continue
        let score = (3.2 * overlap) - (0.02 * item.span)
        if (preferred.has(item.kind)) score += 2.8
        if (item.kind === 'equation' && preferred.has('equation')) score += 0.6
        if (score > lineScore) {
          bestLine = item.token
          lineScore = score
        }
      }
      // Reader-only formatting can move lines. Prefer a unique text match.
      // Ties require real source-line overlap, never a nearby block.
      return first >= 0.58 && first - second >= 0.08 ? bestText : bestLine
    },
  }
}
