const PAGE_SELECTOR = '[data-kb-page-marker]'

function pageNumber(node?: HTMLElement): number {
  const n = Number(node?.dataset.kbPageMarker)
  return Number.isSafeInteger(n) && n > 0 ? n : 0
}

// Loose text matching can attach a block to a much earlier page. In a run
// of consecutive physical markers the rendered boundaries are authoritative.
// Leave gaps and truncated runs to the block-based fallback.
function pageBefore(
  root: HTMLElement,
  isBefore: (node: HTMLElement) => boolean,
  knownPage: number,
): number {
  const markers = root.querySelectorAll<HTMLElement>(PAGE_SELECTOR)
  let low = 0
  let high = markers.length
  while (low < high) {
    const mid = Math.floor((low + high) / 2)
    if (isBefore(markers[mid]!)) low = mid + 1
    else high = mid
  }
  const page = pageNumber(markers[low - 1])
  if (!page) return 0
  if (low === markers.length) return page < knownPage ? 0 : page
  return pageNumber(markers[low]) === page + 1 ? page : 0
}

export function readerTargetPage(root: HTMLElement | null, target: HTMLElement | null, blockPage: number): number {
  if (!root || !target || !root.contains(target)) return 0
  return pageBefore(root, marker => (
    marker === target || Boolean(marker.compareDocumentPosition(target) & Node.DOCUMENT_POSITION_FOLLOWING)
  ), blockPage)
}

// During an automatic jump the next page can start inside the normal
// scroll probe. Follow the visible target until the reader takes over.
export function readerFocusPage(root: HTMLElement): number {
  const block = root.querySelector<HTMLElement>('.kb-reader-focus')
  if (!block) return 0
  const target = block.querySelector<HTMLElement>('mark.kb-reader-inline-hit') || block
  const viewport = root.getBoundingClientRect()
  const rect = target.getBoundingClientRect()
  if (!rect.height || rect.bottom <= viewport.top || rect.top >= viewport.bottom) return 0
  return readerTargetPage(root, target, 0)
}

export function readerScrollPage(root: HTMLElement, probeOffset: number, maxPage: number): number {
  const probeY = root.getBoundingClientRect().top + probeOffset
  return pageBefore(root, marker => marker.getBoundingClientRect().top <= probeY, maxPage)
}

export function readerPageMarker(root: HTMLElement, page: number): HTMLElement | null {
  return root.querySelector<HTMLElement>(`[data-kb-page-marker="${page}"]`)
}
