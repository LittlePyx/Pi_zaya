import { useCallback, useEffect, useMemo, useRef, type RefObject } from 'react'
import type { CiteDetail } from '../citationState'
import type { ReaderCitation } from './readerCitationScopes'
import type { ReaderCitationPopoverOpenEvent } from '../useReaderCitationPopover'

interface UseReaderInlineCitationHoverOptions {
  open: boolean
  contentRef: RefObject<HTMLDivElement | null>
  citeDetails: ReaderCitation[]
  markdown: string
  showCitation: (detail: CiteDetail, event: ReaderCitationPopoverOpenEvent) => void
  closeCitation: () => void
}

export function useReaderInlineCitationHover({
  open,
  contentRef,
  citeDetails,
  markdown,
  showCitation,
  closeCitation,
}: UseReaderInlineCitationHoverOptions) {
  const openTimerRef = useRef<number | null>(null)
  const closeTimerRef = useRef<number | null>(null)
  const openedByHoverRef = useRef(false)

  const citeByAnchor = useMemo(() => {
    const map = new Map<string, CiteDetail>()
    for (const item of citeDetails || []) {
      const anchor = String(item?.anchor || '').trim()
      if (anchor) map.set(anchor, item)
    }
    return map
  }, [citeDetails])

  const citeByNum = useMemo(() => {
    const map = new Map<number, CiteDetail>()
    const repeated = new Set<number>()
    for (const item of citeDetails || []) {
      if (item?.syntheticNumber || item?.scopeLine) continue
      const n = Number(item?.num || item?.displayNum || 0)
      if (map.has(n)) repeated.add(n)
      if (Number.isInteger(n) && n > 0) map.set(n, item)
    }
    for (const n of repeated) map.delete(n)
    return map
  }, [citeDetails])

  const clearTimers = useCallback(() => {
    if (openTimerRef.current != null) {
      window.clearTimeout(openTimerRef.current)
      openTimerRef.current = null
    }
    if (closeTimerRef.current != null) {
      window.clearTimeout(closeTimerRef.current)
      closeTimerRef.current = null
    }
  }, [])

  const cancelHoverClose = useCallback(() => {
    if (closeTimerRef.current != null) {
      window.clearTimeout(closeTimerRef.current)
      closeTimerRef.current = null
    }
  }, [])

  const scheduleHoverClose = useCallback(() => {
    if (!openedByHoverRef.current) return
    cancelHoverClose()
    closeTimerRef.current = window.setTimeout(() => {
      closeTimerRef.current = null
      if (openedByHoverRef.current) {
        openedByHoverRef.current = false
        closeCitation()
      }
    }, 240)
  }, [cancelHoverClose, closeCitation])

  const markPinnedByClick = useCallback(() => {
    clearTimers()
    openedByHoverRef.current = false
  }, [clearTimers])

  useEffect(() => {
    if (!open || !citeDetails.length) {
      clearTimers()
      openedByHoverRef.current = false
      return
    }
    const root = contentRef.current
    if (!root) return

    const resolveLinkDetail = (link: HTMLAnchorElement): CiteDetail | null => {
      const rawHref = String(link.getAttribute('href') || '').trim()
      const hashIdx = rawHref.lastIndexOf('#')
      const anchor = hashIdx >= 0 ? decodeURIComponent(rawHref.slice(hashIdx + 1)).trim() : ''
      if (anchor && citeByAnchor.has(anchor)) {
        return citeByAnchor.get(anchor) || null
      }
      const textMatch = String(link.textContent || '').match(/(\d{1,4})/)
      if (textMatch) {
        const num = Number(textMatch[1])
        if (citeByNum.has(num)) return citeByNum.get(num) || null
      }
      return null
    }

    const handleMouseOver = (event: MouseEvent) => {
      const target = event.target as HTMLElement | null
      const link = target?.closest?.('a.kb-cite-chip-sysb, a.kb-cite-chip') as HTMLAnchorElement | null
      if (!link || !root.contains(link)) return
      const detail = resolveLinkDetail(link)
      if (!detail) return
      cancelHoverClose()
      if (openTimerRef.current != null) {
        window.clearTimeout(openTimerRef.current)
      }
      openTimerRef.current = window.setTimeout(() => {
        openTimerRef.current = null
        const rect = link.getBoundingClientRect()
        openedByHoverRef.current = true
        showCitation(detail, {
          hover: true,
          clientX: Math.round(rect.left + rect.width / 2),
          clientY: Math.round(rect.bottom + 4),
        })
      }, 130)
    }

    const handleMouseOut = (event: MouseEvent) => {
      const target = event.target as HTMLElement | null
      const link = target?.closest?.('a.kb-cite-chip-sysb, a.kb-cite-chip') as HTMLAnchorElement | null
      if (!link || !root.contains(link)) return
      const related = event.relatedTarget as Node | null
      if (related && link.contains(related)) return
      if (openTimerRef.current != null) {
        window.clearTimeout(openTimerRef.current)
        openTimerRef.current = null
      }
      scheduleHoverClose()
    }

    root.addEventListener('mouseover', handleMouseOver)
    root.addEventListener('mouseout', handleMouseOut)
    return () => {
      clearTimers()
      root.removeEventListener('mouseover', handleMouseOver)
      root.removeEventListener('mouseout', handleMouseOut)
    }
  }, [cancelHoverClose, citeByAnchor, citeByNum, citeDetails.length, clearTimers, contentRef, markdown, open, scheduleHoverClose, showCitation])

  return {
    cancelHoverClose,
    scheduleHoverClose,
    markPinnedByClick,
  }
}
