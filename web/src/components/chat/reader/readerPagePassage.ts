import type { ContinuedQuote } from './continuedQuote'
import type { ReaderDocBlock } from '../../../api/references'
import { isTableRowQuote } from './readerDomUtils'
import '../../../styles/readerPagePassage.css'

// A verified local excerpt has an exact text and a physical page. Never
// resolve a duplicate by rank, formula syntax or a match on a different page.
interface PagePassage {
  target: HTMLElement
  matched: boolean
  ranges: Range[]
  prefixes?: Map<Range, string>
}

interface Line {
  block: HTMLElement
  start: number
  text: string
  source: string
  prefix?: string
}

const normalize = (text: string) => text.replace(/\s+/g, ' ').trim()
const allowedInline = 'a.kb-cite-chip-sysb[href^="#kb-cite-reader-"],mark.kb-reader-inline-hit,strong,em,b,i,sub,sup'
const headings = 'h1,h2,h3,h4,h5,h6'

function startsWithHeading(root: HTMLElement, block: HTMLElement, literal: string, needle: string) {
  // Chunking may leave out the section number. The full printed title
  // and the start of its immediately following paragraph are still required.
  // The reader itself is inside a labelled region. Only inspect the article.
  const owner = block.closest('a,button,[role],[tabindex],[contenteditable]')
  if ((owner && owner !== root && root.contains(owner)) || block.querySelector('a,button')) return false
  const title = literal.replace(/^\d{1,3}(?:\.\d{1,3}){0,5}\.?\s+/, '')
  return [literal, title].some(s => s.length >= 3 && needle.startsWith(s + ' ') && needle.length >= s.length + 9)
}

// The Markdown renderer turns literal addresses in author lists into
// links. Permit only a complete, unchanged address. Never follow the link.
function plainAddress(node: HTMLElement) {
  if (!(node instanceof HTMLAnchorElement) || node.childNodes.length !== 1 || !(node.firstChild instanceof Text)
    || node.target !== '_blank' || !node.relList.contains('noreferrer')
    || node.matches('[download],[tabindex],[role],[contenteditable]')) return false
  const text = node.firstChild.data
  return /^[a-z0-9._+-]+@[a-z0-9.-]+\.[a-z]{2,}$/i.test(text) && node.getAttribute('href') === 'mailto:' + text
}

function readable(block: HTMLElement) {
  return !block.closest('[hidden], [aria-hidden="true"]') && block.getClientRects().length > 0
    && getComputedStyle(block).visibility === 'visible'
    && !block.querySelector('p,li,table,[data-kb-page-marker]')
}

// KaTeX renders a visual tree and a MathML tree. Only the source annotation
// can be compared with the original TeX, and the entire formula is one unit.
function inlineMathSource(node: HTMLElement) {
  if (node.children.length !== 2 || node.closest('.katex-display')
    || node.querySelector('a,button,input,select,textarea,[tabindex],[contenteditable],[hidden],.katex')) return ''
  const annotations = node.querySelectorAll(':scope > .katex-mathml > math > semantics > annotation[encoding="application/x-tex"]')
  const visual = node.querySelector<HTMLElement>(':scope > .katex-html[aria-hidden="true"]')
  if (annotations.length !== 1 || !visual || !visual.getClientRects().length || getComputedStyle(visual).visibility !== 'visible') return ''
  const tex = annotations[0].textContent
  return tex ? '$' + tex + '$' : ''
}

function inlineSource(node: Node): string {
  if (node instanceof HTMLElement) {
    if (node.matches('span.katex')) return inlineMathSource(node) || '\uFFFC'
    if (node.matches('mark.kb-reader-inline-hit')) return Array.from(node.childNodes, inlineSource).join('')
  }
  return node.textContent || ''
}

function passageText(block: HTMLElement, range?: Range) {
  if (!block.querySelector('.katex')) return range ? range.toString() : block.textContent || ''
  return Array.from(block.childNodes, child => {
    if (range && !range.intersectsNode(child)) return ''
    const text = inlineSource(child)
    const start = range?.startContainer === child ? range.startOffset : 0
    const end = range?.endContainer === child ? range.endOffset : text.length
    return text.slice(start, end)
  }).join('')
}

function sourcePrefix(block: HTMLElement, text: string, blocks: ReaderDocBlock[], page: number): string {
  // Only an explicit marker in the original Markdown can connect an
  // introductory paragraph to the first item. A computed ordinal is not proof.
  const item = block.matches('p:first-child') ? block.parentElement : block
  if (!item?.matches('ol > li:first-child[data-kb-block-id]') || !item.dataset.kbAnchorId) return ''
  const list = item.parentElement as HTMLOListElement
  // CSS resets can suppress native markers. In that case the source marker
  // still belongs to the passage. Do not replace a Roman or alphabetic one.
  if (list.reversed || list.hasAttribute('type') || item.hasAttribute('value')
    || !['none', 'decimal'].includes(getComputedStyle(item).listStyleType)) return ''
  const rows = blocks.filter(row => row.block_id === item.dataset.kbBlockId)
  const row = rows[0]
  if (rows.length !== 1 || row.anchor_id !== item.dataset.kbAnchorId || row.kind !== 'list_item'
    || row.page_start !== page || row.page_end !== page || normalize(row.raw_text || '') !== text
    || !row.list_marker || !/^\d{1,6}\.$/.test(row.list_marker) || row.list_marker !== list.start + '.') return ''
  return row.list_marker + ' '
}

function adjacent(a: HTMLElement, b: HTMLElement, prefix?: string) {
  // A numbered title such as "3. Methods" can render as a one-item list.
  // Its ordinal is generated by the browser and must never be synthesized.
  const previous = a.matches('ol > li:only-child') ? a.parentElement! : a
  const next = prefix ? b.closest('ol') : b
  if (!next || (!prefix && b.tagName !== 'P') || previous.nextElementSibling !== next) return false
  if (previous === a && a.tagName !== 'P' && (prefix || !a.matches(headings))) return false
  for (let node = previous.nextSibling; node && node !== next; node = node.nextSibling) {
    if (node.textContent?.trim()) return false
  }
  return true
}

// Convert offsets in whitespace-normalized text to DOM boundaries. Keep
// whole citation chips intact. Never split or clone interactive elements.
function boundary({ block, source }: Line, offset: number) {
  let position = 0
  let raw = -1
  for (const word of source.matchAll(/\S+/g)) {
    if (offset <= position + word[0].length) {
      raw = word.index! + offset - position
      break
    }
    position += word[0].length + 1
  }
  if (raw < 0) return null
  for (const [i, child] of Array.from(block.childNodes).entries()) {
    const length = inlineSource(child).length
    if (raw === 0) return { node: block, offset: i }
    if (raw < length) return child instanceof Text ? { node: child, offset: raw } : null
    raw -= length
  }
  return raw === 0 ? { node: block, offset: block.childNodes.length } : null
}

function rangesFor(lines: Line[], start: number, end: number, needle: string, prefixes?: Map<Range, string>): Range[] {
  const ranges: Range[] = []
  const selected: string[] = []
  for (const entry of lines) {
    if (entry.start >= end || entry.start + entry.text.length <= start) continue
    // Reference paragraphs can wrap an entire page of plain text in a
    // single span. Work inside the inert body, never across a row action.
    const { block } = entry
    let line = entry
    if (block.matches('p.kb-md-reference-entry')) {
      const body = block.querySelector<HTMLElement>(':scope > span.kb-md-reference-entry-body')
      if (!body || block.childNodes.length !== 1 || !readable(body)
        || block.matches('.kb-md-reference-entry-clickable,[role],[tabindex],[contenteditable]')
        || body.matches('[role],[tabindex],[contenteditable]') || body.childElementCount) return []
      line = { ...entry, block: body }
    }
    const prefix = line.prefix || ''
    const from = Math.max(0, start - line.start)
    const to = Math.min(line.text.length, end - line.start)
    if ((from > 0 && from < prefix.length) || to <= prefix.length) return []
    const a = boundary(line, Math.max(0, from - prefix.length))
    const b = boundary(line, to - prefix.length)
    if (!a || !b) return []
    const range = document.createRange()
    range.setStart(a.node, a.offset)
    range.setEnd(b.node, b.offset)
    // A text layer can put an entire physical page into one paragraph.
    // An unrelated link elsewhere in that paragraph must not invalidate it.
    for (const el of line.block.querySelectorAll<HTMLElement>('*')) {
      if (!range.intersectsNode(el)) continue
      const formula = el.closest<HTMLElement>('span.katex')
      if (formula) {
        if (el === formula && (!readable(formula) || !inlineMathSource(formula))) return []
        continue
      }
      if ((!el.matches(allowedInline) && !plainAddress(el)) || !readable(el)) return []
    }
    if (prefix && !from) prefixes?.set(range, prefix)
    selected.push((prefixes?.get(range) || '') + passageText(line.block, range))
    ranges.push(range)
  }
  return normalize(selected.join(' ')) === needle ? ranges : []
}

function betweenMarkers(row: HTMLTableRowElement, marker?: HTMLElement, next?: HTMLElement) {
  return (!marker || (marker.compareDocumentPosition(row) & Node.DOCUMENT_POSITION_FOLLOWING) !== 0)
    && (!next || (next.compareDocumentPosition(row) & Node.DOCUMENT_POSITION_PRECEDING) !== 0)
}

function tableRanges(row: HTMLTableRowElement, expected: string[], header = false): Range[] | null {
  const cells = Array.from(row.cells)
  if (cells.length !== expected.length) return null
  const ranges: Range[] = []
  for (const [i, block] of cells.entries()) {
    const text = expected[i]
    if (block.colSpan !== 1 || block.rowSpan !== 1 || !readable(block)
      || (header && block.tagName !== 'TH') || normalize(passageText(block)) !== text) return null
    // An empty stub heading is part of the alignment but has no text to mark.
    if (header && i === 0 && !text && !block.childElementCount) continue
    if (!text) return null
    const range = rangesFor([{ block, text, start: 0, source: passageText(block) }], 0, text.length, text)
    if (range.length !== 1) return null
    ranges.push(range[0])
  }
  return ranges
}

export function findTablePassage(root: HTMLElement, quote: string, marker?: HTMLElement, next?: HTMLElement): PagePassage | null {
  if (quote.length > 900 || quote.includes('\\|') || !isTableRowQuote(quote)) return null
  const lines = quote.trim().split(/\r?\n/).map(line => line.trim().slice(1, -1).split('|').map(normalize))
  const values = lines[lines.length - 1]
  if (values.length > 32 || !values.every(Boolean)) return null
  const header = lines.length === 3 ? lines[0] : null
  if (header && (header.length !== values.length || lines[1].length !== values.length
    || !lines[1].every(cell => /^:?-{3,}:?$/.test(cell)))) return null
  let result: PagePassage | null = null
  for (const row of root.querySelectorAll<HTMLTableRowElement>('tbody > tr')) {
    if (!betweenMarkers(row, marker, next)) continue
    let headings: Range[] = []
    if (header) {
      // The quoted header, divider and data must be contiguous in the source.
      const table = row.closest('table')
      const head = table?.tHead
      if (!table || !head || head.rows.length !== 1 || table.tBodies[0]?.rows[0] !== row
        || !betweenMarkers(head.rows[0], marker, next)) continue
      const matches = tableRanges(head.rows[0], header, true)
      if (!matches) continue
      headings = matches
    }
    const cells = tableRanges(row, values)
    if (!cells) continue
    if (result) return null
    result = { target: row, matched: true, ranges: [...headings, ...cells] }
  }
  return result
}

export async function verifiedParagraph(
  blocks: ReaderDocBlock[], blockId: string, anchorId: string, quote: string, digest: string,
): Promise<ReaderDocBlock | null> {
  if (!blockId || !anchorId || !/^[0-9a-f]{64}$/.test(digest) || quote.length < 16 || quote.length > 900) return null
  const matches = blocks.filter(b => b.block_id === blockId || b.anchor_id === anchorId)
  const block = matches[0]
  if (matches.length !== 1 || block.block_id !== blockId || block.anchor_id !== anchorId
      || block.kind !== 'paragraph' || block.page_start || block.page_end || block.heading_path) return null
  const raw = block.raw_text || ''
  if (!raw.includes(quote) || raw.indexOf(quote) !== raw.lastIndexOf(quote)
      || blocks.some(b => b !== block && b.raw_text?.includes(quote))) return null
  try {
    const bytes = new TextEncoder().encode(raw)
    const actual = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))
    return Array.from(actual, n => n.toString(16).padStart(2, '0')).join('') === digest ? block : null
  } catch {
    return null
  }
}

export function findParagraphPassage(root: HTMLElement, block: ReaderDocBlock, quote: string): PagePassage | null {
  if (root.querySelector('[data-kb-page-marker]')) return null
  const matches = Array.from(root.querySelectorAll<HTMLElement>('p[data-kb-block-id][data-kb-anchor-id]'))
    .filter(p => p.dataset.kbBlockId === block.block_id || p.dataset.kbAnchorId === block.anchor_id)
  const target = matches[0]
  if (matches.length !== 1 || target.dataset.kbBlockId !== block.block_id
      || target.dataset.kbAnchorId !== block.anchor_id || !readable(target)) return null
  const source = passageText(target)
  const text = normalize(source)
  const needle = normalize(quote)
  const start = text.indexOf(needle)
  if (text !== normalize(block.raw_text || '') || start < 0 || start !== text.lastIndexOf(needle)) return null
  const ranges = rangesFor([{ block: target, source, start: 0, text }], start, start + needle.length, needle)
  return ranges.length === 1 ? { target, ranges, matched: true } : null
}

export function findPagePassage(root: HTMLElement, page: number | undefined, quote: string, blocks: ReaderDocBlock[] = []): PagePassage | null {
  if (!page || !Number.isSafeInteger(page) || page < 1) return null
  const markers = Array.from(root.querySelectorAll<HTMLElement>('[data-kb-page-marker]'))
  const index = markers.findIndex(m => Number(m.dataset.kbPageMarker) === page)
  const marker = markers[index]
  if (!marker || markers.some((m, i) => i !== index && Number(m.dataset.kbPageMarker) === page)) return null
  const next = markers[index + 1]
  const fallback = { target: marker, matched: false, ranges: [] }
  const raw = normalize(quote)
  if (raw.length < 8 || raw.length > 900) return fallback
  if (isTableRowQuote(quote)) return findTablePassage(root, quote, marker, next) || fallback
  // Only the label's emphasis is formatting. Verify it against the actual
  // strong element below before treating the rest as an exact source quote.
  const caption = raw.match(/^\*\*((?:Table|Figure) S?\d{1,3}[a-z]?[.:])\*\*(?= \S)/)
  const needle = caption ? caption[1] + raw.slice(caption[0].length) : raw

  const runs: Line[][] = []
  for (const block of root.querySelectorAll<HTMLElement>('p,li,td,th,figcaption,' + headings)) {
    if (!(marker.compareDocumentPosition(block) & Node.DOCUMENT_POSITION_FOLLOWING)) continue
    if (next && !(next.compareDocumentPosition(block) & Node.DOCUMENT_POSITION_PRECEDING)) break
    if (!readable(block)) continue
    const source = passageText(block)
    const literal = normalize(source)
    if (!literal) continue
    if (block.matches(headings) && !startsWithHeading(root, block, literal, needle)) continue
    const prefix = blocks.length && /(?:^|\s)\d{1,6}\.\s/.test(needle) ? sourcePrefix(block, literal, blocks, page) : ''
    const text = prefix + literal
    const run = runs.at(-1)
    const last = run?.at(-1)
    const line = { block, source, text, prefix }
    if (run && last && adjacent(last.block, block, prefix)) run.push({ ...line, start: last.start + last.text.length + 1 })
    else runs.push([{ ...line, start: 0 }])
  }
  let found: PagePassage | null = null
  for (const run of runs) {
    const full = run.map(line => line.text).join(' ')
    const start = full.indexOf(needle)
    if (start < 0) continue
    if (found || full.lastIndexOf(needle) !== start) return fallback
    const end = start + needle.length
    if (/[A-Za-z0-9]$/.test(needle) && /^\$\s*[\^_]/.test(full.slice(end))) return fallback
    const prefixes = new Map<Range, string>()
    const ranges = rangesFor(run, start, end, needle, prefixes)
    if (!ranges.length) return fallback
    const first = run.find(line => line.start + line.text.length > start)!
    const target = first.block
    if (caption) {
      const label = target.firstElementChild
      if (start !== first.start || !target.matches('p,figcaption') || !(label instanceof HTMLElement) || label.tagName !== 'STRONG'
        || label.textContent !== caption[1] || label.childElementCount || !ranges[0].intersectsNode(label)
        || label.matches('[role],[tabindex],[contenteditable]') || !readable(label)) return fallback
    }
    found = { target, ranges, matched: true, prefixes }
  }
  return found || fallback
}

export function findBoundPassage(
  root: HTMLElement, page: number | undefined, quote: string, blocks: ReaderDocBlock[], pair?: ContinuedQuote | null,
): PagePassage | null {
  if (pair === undefined) return findPagePassage(root, page, quote, blocks)
  const fallback = findPagePassage(root, page, '')
  if (!fallback || !pair || pair.page !== page) return fallback
  const markers = Array.from(root.querySelectorAll<HTMLElement>('[data-kb-page-marker]'))
  if (Number(markers[markers.indexOf(fallback.target) + 1]?.dataset.kbPageMarker) !== page + 1) return fallback
  const a = findPagePassage(root, page, pair.first, blocks)
  const b = findPagePassage(root, page + 1, pair.second, blocks)
  if (!a?.matched || !b?.matched) return fallback
  return { ...a, ranges: [...a.ranges, ...b.ranges], prefixes: new Map([...(a.prefixes || []), ...(b.prefixes || [])]) }
}

export function markPagePassage(hit: PagePassage): HTMLElement | null {
  let first: HTMLElement | null = null
  let measured: HTMLElement | null = null
  for (const range of hit.ranges) {
    const mark = document.createElement('mark')
    mark.className = 'kb-reader-inline-hit'
    range.surroundContents(mark)
    const prefix = hit.prefixes?.get(range)
    if (prefix) {
      const number = document.createElement('span')
      number.dataset.kbReaderOrdinal = '1'
      number.textContent = prefix
      mark.prepend(number)
    }
    if (first && mark.closest('tbody > tr') === hit.target && /\d/.test(mark.textContent || '')) measured ??= mark
    first ??= mark
  }
  // Keep the first numeric field in view inside wide, horizontally scrollable tables.
  const wrap = measured?.closest<HTMLElement>('.kb-table-wrap')
  if (measured && wrap && wrap.scrollWidth > wrap.clientWidth) {
    const cell = measured.getBoundingClientRect()
    const frame = wrap.getBoundingClientRect()
    if (cell.left < frame.left || cell.right > frame.right) {
      wrap.scrollLeft += (cell.left + cell.right - frame.left - frame.right) / 2
    }
  }
  return first
}
