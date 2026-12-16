import { useCallback, useEffect, useMemo, useRef, useState, type RefObject } from 'react'
import type { ReaderDocBlock } from '../../../api/references'
import { readerFocusPage, readerPageMarker, readerScrollPage } from './readerPageMarkers'
import { resolveDirectTargetNode } from './readerDomUtils'

export interface UseReaderPageSyncArgs {
  open: boolean
  markdownVisible: boolean
  activeAltIndex: number
  sourcePath: string
  locateRequestId?: number | string
  markdown: string
  readerBlocks: ReaderDocBlock[]
  activeLocatedPage: number
  contentRef: RefObject<HTMLDivElement | null>
}

export interface UseReaderPageSyncResult {
  currentPage: number
  maxPage: number
  hasMultiPage: boolean
  jumpToPdfPage: (targetPage: number) => boolean
}

const KB_PAGE_MARKER_RE = /<!--\s*kb_page:\s*(\d+)\s*-->/i

function buildLineToPageMap(markdown: string): { linePages: Map<number, number>; markerMaxPage: number } {
  const linePages = new Map<number, number>()
  if (!markdown) return { linePages, markerMaxPage: 0 }
  const lines = markdown.split(/\r?\n/)
  let activePage = 0
  let markerMaxPage = 0
  for (let i = 0; i < lines.length; i += 1) {
    const match = KB_PAGE_MARKER_RE.exec(lines[i] || '')
    if (match) {
      const parsed = Number(match[1] || 0)
      if (Number.isFinite(parsed) && parsed > 0) {
        activePage = Math.floor(parsed)
        if (activePage > markerMaxPage) markerMaxPage = activePage
      }
    }
    if (activePage > 0) {
      linePages.set(i + 1, activePage)
    }
  }
  return { linePages, markerMaxPage }
}

function offsetWithinRoot(root: HTMLElement, target: HTMLElement): number {
  const rootRect = root.getBoundingClientRect()
  const targetRect = target.getBoundingClientRect()
  const rectTop = targetRect.top - rootRect.top + root.scrollTop
  if (Number.isFinite(rectTop)) return rectTop
  let offsetTop = 0
  let cursor: HTMLElement | null = target
  while (cursor && cursor !== root) {
    offsetTop += cursor.offsetTop
    cursor = cursor.offsetParent as HTMLElement | null
  }
  return offsetTop
}

export function useReaderPageSync({
  open,
  markdownVisible,
  activeAltIndex,
  sourcePath,
  locateRequestId,
  markdown,
  readerBlocks,
  activeLocatedPage,
  contentRef,
}: UseReaderPageSyncArgs): UseReaderPageSyncResult {
  const sessionKey = `${sourcePath}::${String(locateRequestId ?? '')}::${activeAltIndex}`
  const interruptedJump = useRef('')
  const deferredJump = useRef<{ key: string; page: number } | null>(null)
  const [scrollState, setScrollState] = useState<{ key: string; page: number }>({
    key: sessionKey,
    page: 0,
  })
  const manualJumpLockRef = useRef<{
    key: string
    page: number
    scrollTop: number
    until: number
  } | null>(null)

  const { orderedBlockPages, blockPageById, anchorPageById, maxPage, hasMarkers } = useMemo(() => {
    const { linePages, markerMaxPage } = buildLineToPageMap(markdown)
    const bMap = new Map<string, number>()
    const aMap = new Map<string, number>()
    let highest = Math.max(markerMaxPage, Number(activeLocatedPage) || 0)

    const sorted = [...(readerBlocks || [])].sort((left, right) => {
      const leftOrder = Number(left.order_index ?? left.line_start ?? 0)
      const rightOrder = Number(right.order_index ?? right.line_start ?? 0)
      return leftOrder - rightOrder
    })

    const ordered: Array<{
      blockId: string
      anchorId: string
      kind: string
      page: number
      pageEnd: number
    }> = []
    let runningPage = 1

    for (const blk of sorted) {
      const explicitStart = Number(blk.page_start || 0)
      const explicitEnd = Number(blk.page_end || 0)
      const lineStart = Number(blk.line_start || 0)
      const markerPage = lineStart > 0 ? (linePages.get(lineStart) || 0) : 0
      const resolvedStart = (Number.isFinite(explicitStart) && explicitStart > 0)
        ? Math.floor(explicitStart)
        : (markerPage > 0 ? markerPage : 0)
      const resolvedEnd = (Number.isFinite(explicitEnd) && explicitEnd > 0)
        ? Math.floor(explicitEnd)
        : resolvedStart

      if (resolvedStart > 0) {
        runningPage = resolvedStart
      }
      if (resolvedStart > highest) highest = resolvedStart
      if (resolvedEnd > highest) highest = resolvedEnd

      const effectiveBlockPage = resolvedStart > 0 ? resolvedStart : (markerMaxPage > 0 ? runningPage : 0)
      if (effectiveBlockPage > 0) {
        const blockId = String(blk.block_id || '').trim()
        const anchorId = String(blk.anchor_id || '').trim()
        const kind = String(blk.kind || '').trim()
        if (blockId) bMap.set(blockId, effectiveBlockPage)
        if (anchorId) aMap.set(anchorId, effectiveBlockPage)
        ordered.push({
          blockId,
          anchorId,
          kind,
          page: effectiveBlockPage,
          pageEnd: Math.max(effectiveBlockPage, resolvedEnd),
        })
      }
    }

    return {
      orderedBlockPages: ordered,
      hasMarkers: markerMaxPage > 0,
      blockPageById: bMap,
      anchorPageById: aMap,
      maxPage: Math.max(1, highest),
    }
  }, [activeLocatedPage, markdown, readerBlocks])

  const hasMultiPage = maxPage > 1 && (hasMarkers || orderedBlockPages.length > 0)

  useEffect(() => {
    interruptedJump.current = ''
  }, [open, sessionKey])

  useEffect(() => {
    if (!open || !hasMultiPage || !markdownVisible) return
    const root = contentRef.current
    if (!root) return

    let rafId = 0
    const releaseFocus = () => { interruptedJump.current = sessionKey }
    const syncCurrentPageFromScroll = () => {
      rafId = 0
      const lock = manualJumpLockRef.current
      if (
        lock
        && lock.key === sessionKey
        && performance.now() < lock.until
        && Math.abs(root.scrollTop - lock.scrollTop) <= 48
      ) {
        setScrollState((prev) => (
          prev.key === sessionKey && prev.page === lock.page
            ? prev
            : { key: sessionKey, page: lock.page }
        ))
        return
      }

      const bottomReached = root.scrollTop + root.clientHeight >= root.scrollHeight - 20
      const probeOffset = Math.min(148, Math.max(52, root.clientHeight * 0.28))
      const focusPage = hasMarkers && interruptedJump.current !== sessionKey ? readerFocusPage(root) : 0
      const markerPage = focusPage || (hasMarkers
        ? readerScrollPage(root, bottomReached ? root.clientHeight + 20 : probeOffset, maxPage) : 0)
      if (markerPage) {
        setScrollState(prev => prev.key === sessionKey && prev.page === markerPage ? prev : { key: sessionKey, page: markerPage })
        return
      }

      const blockNodes = Array.from(root.querySelectorAll<HTMLElement>('[data-kb-block-id], [data-kb-anchor-id]'))
      if (blockNodes.length <= 0) return

      if (bottomReached) {
        for (let idx = blockNodes.length - 1; idx >= 0; idx -= 1) {
          const node = blockNodes[idx]!
          const bId = String(node.getAttribute('data-kb-block-id') || '').trim()
          const aId = String(node.getAttribute('data-kb-anchor-id') || '').trim()
          const page = (bId ? blockPageById.get(bId) : 0) || (aId ? anchorPageById.get(aId) : 0) || 0
          if (page > 0) {
            setScrollState((prev) => (
              prev.key === sessionKey && prev.page === page ? prev : { key: sessionKey, page }
            ))
            return
          }
        }
      }

      const probeTop = root.scrollTop + probeOffset
      let activePage = 0
      for (const node of blockNodes) {
        const bId = String(node.getAttribute('data-kb-block-id') || '').trim()
        const aId = String(node.getAttribute('data-kb-anchor-id') || '').trim()
        const page = (bId ? blockPageById.get(bId) : 0) || (aId ? anchorPageById.get(aId) : 0) || 0
        if (page <= 0) continue
        const top = offsetWithinRoot(root, node)
        if (top > probeTop && activePage > 0) break
        activePage = page
        if (top > probeTop) break
      }

      if (activePage > 0) {
        setScrollState((prev) => (
          prev.key === sessionKey && prev.page === activePage ? prev : { key: sessionKey, page: activePage }
        ))
      }
    }

    const handleScroll = () => {
      if (rafId) return
      rafId = window.requestAnimationFrame(syncCurrentPageFromScroll)
    }

    const intents = ['wheel', 'touchstart', 'pointerdown', 'keydown']
    for (const intent of intents) root.addEventListener(intent, releaseFocus, { passive: true })
    root.addEventListener('scroll', handleScroll, { passive: true })
    return () => {
      for (const intent of intents) root.removeEventListener(intent, releaseFocus)
      if (rafId) window.cancelAnimationFrame(rafId)
      root.removeEventListener('scroll', handleScroll)
    }
  }, [anchorPageById, blockPageById, contentRef, hasMarkers, hasMultiPage, markdownVisible, maxPage, open, sessionKey])

  const jumpToPdfPage = useCallback((rawTargetPage: number): boolean => {
    const parsed = Math.floor(Number(rawTargetPage) || 0)
    if (!Number.isFinite(parsed) || parsed <= 0) return false
    const clamped = Math.max(1, Math.min(maxPage, parsed))
    const root = contentRef.current
    if (!root) return false

    // The markdown pane has no measurable layout in PDF-only mode.
    if (!markdownVisible) {
      deferredJump.current = { key: sessionKey, page: clamped }
      setScrollState({ key: sessionKey, page: clamped })
      return true
    }
    let resolvedNode = readerPageMarker(root, clamped)
    const candidates = resolvedNode ? [] : [
      ...orderedBlockPages.filter((entry) => entry.page === clamped),
      ...orderedBlockPages.filter((entry) => entry.page < clamped && entry.pageEnd >= clamped),
      ...orderedBlockPages.filter((entry) => entry.page > clamped),
    ]
    if (!resolvedNode && candidates.length <= 0 && orderedBlockPages.length > 0) {
      candidates.push(orderedBlockPages[orderedBlockPages.length - 1]!)
    }

    let resolvedPage = clamped
    for (const cand of candidates) {
      const direct = resolveDirectTargetNode(root, readerBlocks, {
        blockId: cand.blockId || undefined,
        anchorId: cand.anchorId || undefined,
        anchorKind: cand.kind || undefined,
      }).target
      const fallback = (
        (cand.blockId
          ? root.querySelector<HTMLElement>(`[data-kb-block-id="${CSS.escape(cand.blockId)}"]`)
          : null)
        || (cand.anchorId
          ? root.querySelector<HTMLElement>(`[data-kb-anchor-id="${CSS.escape(cand.anchorId)}"]`)
          : null)
      )
      const hit = direct || fallback
      if (hit) {
        resolvedNode = hit
        resolvedPage = cand.page
        break
      }
    }
    if (!resolvedNode) return false

    // Signal manual navigation intent so pending initial locate retries do not
    // bounce scrollTop back to the initial evidence anchor.
    root.dispatchEvent(new Event('wheel'))

    const maxScrollTop = Math.max(0, root.scrollHeight - root.clientHeight)
    const targetTop = offsetWithinRoot(root, resolvedNode)
    const nextScrollTop = Math.max(0, Math.min(maxScrollTop, targetTop - 28))
    manualJumpLockRef.current = {
      key: sessionKey,
      page: resolvedPage,
      scrollTop: nextScrollTop,
      until: performance.now() + 600,
    }
    root.scrollTo({
      top: nextScrollTop,
      behavior: 'auto',
    })
    setScrollState({ key: sessionKey, page: resolvedPage })
    return true
  }, [contentRef, markdownVisible, maxPage, orderedBlockPages, readerBlocks, sessionKey])

  useEffect(() => {
    const pending = deferredJump.current
    if (!pending) return
    if (!open || pending.key !== sessionKey) {
      deferredJump.current = null
      return
    }
    if (!markdownVisible) return
    const raf = window.requestAnimationFrame(() => {
      deferredJump.current = null
      jumpToPdfPage(pending.page)
    })
    return () => window.cancelAnimationFrame(raf)
  }, [jumpToPdfPage, markdownVisible, open, sessionKey])

  const currentPage = (scrollState.key === sessionKey && scrollState.page > 0)
    ? Math.min(maxPage, scrollState.page)
    : Math.max(1, Math.min(maxPage, Number(activeLocatedPage) || 1))

  return {
    currentPage,
    maxPage,
    hasMultiPage,
    jumpToPdfPage,
  }
}
