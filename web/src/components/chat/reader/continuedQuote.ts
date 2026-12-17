// Both pieces must be on their declared physical pages. No nearby-text search.
export interface ContinuedQuote {
  page: number
  first: string
  second: string
}

const normalize = (s: string) => s.replace(/\s+/g, ' ').trim()

/** An absent continuation means one page. Null means the bound pair failed. */
export function continuedQuote(
  markdown: string, page: number | undefined, end: number | undefined, text: string,
): ContinuedQuote | null | undefined {
  if (end === undefined) return undefined
  const quote = normalize(text)
  if (!page || !Number.isSafeInteger(page) || page < 1 || end !== page + 1 || quote.length < 16 || quote.length > 900
    || /[|$<>\u0060]/.test(quote)) return null
  const markers = Array.from(markdown.matchAll(/^[ \t]*<!--[ \t]*kb_page[ \t]*:[ \t]*(\d+)[ \t]*-->[ \t]*\r?$/gim))
  const i = markers.findIndex(m => Number(m[1]) === page)
  if (i < 0 || Number(markers[i + 1]?.[1]) !== end
    || markers.filter(m => Number(m[1]) === page || Number(m[1]) === end).length !== 2) return null

  const side = (n: number) => markdown.slice(markers[n].index! + markers[n][0].length, markers[n + 1]?.index)
  const before = side(i)
  const after = side(i + 1)
  const left = normalize(before)
  const right = normalize(after)
  if (left.includes(quote) || right.includes(quote)
    || !/[a-z][,\u00ad-]?$/.test(left) || !/^[a-z]{2,}\b/.test(right)) return null
  // Preserve the printed hyphen in the first page's actual highlight, even
  // for words that were dehyphenated while creating the searchable chunk.
  const tail = normalize(before.trim().split(/\n\s*\n/).at(-1) || '').slice(-quote.length)
  const head = normalize(after.trim().split(/\n\s*\n/)[0]).slice(0, quote.length)
  const wrapped = /[-\u00ad]$/.test(tail)
  const joins = wrapped ? [tail, tail.slice(0, -1)] : [tail + ' ']
  let match: ContinuedQuote | null = null
  for (const start of joins) {
    const joined = start + head
    const offset = joined.indexOf(quote)
    if (offset < 0 || offset >= start.length || offset + quote.length <= start.length) continue
    const first = tail.slice(offset)
    const second = head.slice(0, offset + quote.length - start.length)
    if (match || joined.lastIndexOf(quote) !== offset || Math.min(first.length, second.length) < 8
      || (offset && !/\s/.test(tail[offset - 1])) || !/[.?!。！？]$/.test(second)
      || left.indexOf(first) !== left.length - first.length || right.lastIndexOf(second) !== 0) return null
    match = { page, first, second }
  }
  return match
}

export function quoteOnPage(pair: ContinuedQuote | undefined, page: number) {
  return !pair ? '' : page === pair.page ? pair.first : page === pair.page + 1 ? pair.second : ''
}
