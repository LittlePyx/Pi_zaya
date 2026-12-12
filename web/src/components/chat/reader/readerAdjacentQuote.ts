import { readerTargetPage } from './readerPageMarkers'

// A PDF text layer can split a single literal into many short paragraphs.
// Match only contiguous plain text on the focused page. A marker, link,
// control, hidden paragraph, table or equation ends the run.
function plainText(block: Node | null): Text | null {
  if (!(block instanceof HTMLParagraphElement) || block.childNodes.length !== 1
    || block.matches('[hidden], [aria-hidden="true"], [data-kb-page-marker]')) return null
  const text = block.firstChild
  return text instanceof Text && text.length <= 8192 && text.data.trim() ? text : null
}

function neighbors(focus: Text, direction: 'previousSibling' | 'nextSibling', limit: number): Text[] {
  const result: Text[] = []
  let cursor: Node | null = focus.parentNode
  for (let length = 0; cursor && length < limit && result.length < 16;) {
    cursor = cursor[direction]
    if (cursor instanceof Text && !cursor.data.trim()) continue
    const text = plainText(cursor)
    if (!text) break
    result.push(text)
    length += text.data.trim().replace(/\s+/g, ' ').length
  }
  return result
}

export function highlightAdjacentParagraphs(root: HTMLElement, block: HTMLElement, quote: string): HTMLElement | null {
  const needle = quote.replace(/\s+/g, ' ').trim()
  const focus = plainText(block)
  if (!focus || needle.length < 24 || needle.length > 900 || !readerTargetPage(root, block, 0)) return null
  const paragraphs = [
    ...neighbors(focus, 'previousSibling', needle.length).reverse(),
    focus,
    ...neighbors(focus, 'nextSibling', needle.length),
  ]
  // Retain the character offsets of each word. Only whitespace may differ.
  const words: { node: Text; start: number; end: number; offset: number }[] = []
  let text = ''
  for (const node of paragraphs) {
    for (const match of node.data.matchAll(/\S+/g)) {
      if (text) text += ' '
      words.push({ node, start: match.index!, end: match.index! + match[0].length, offset: text.length })
      text += match[0]
    }
  }
  const start = text.indexOf(needle)
  if (start < 0 || start !== text.lastIndexOf(needle)) return null
  const end = start + needle.length
  const first = words.find(word => word.offset === start)
  const last = words.find(word => word.offset + word.end - word.start === end)
  if (!first || !last || first.node === last.node) return null
  const selected = paragraphs.slice(paragraphs.indexOf(first.node), paragraphs.indexOf(last.node) + 1)
  if (!selected.includes(focus) || selected.some(node => !node.parentElement?.getClientRects().length)) return null

  // Never wrap a range spanning React-owned elements. Each mark stays in
  // its own paragraph and can be removed by the usual reader cleanup.
  let target: HTMLElement | null = null
  for (const node of selected) {
    const range = document.createRange()
    range.setStart(node, node === first.node ? first.start : 0)
    range.setEnd(node, node === last.node ? last.end : node.length)
    const mark = document.createElement('mark')
    mark.className = 'kb-reader-inline-hit'
    range.surroundContents(mark)
    target ??= mark
  }
  return target
}
