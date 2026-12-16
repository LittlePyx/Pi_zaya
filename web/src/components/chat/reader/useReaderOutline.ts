/* eslint-disable react-hooks/set-state-in-effect */

import { useEffect, useMemo, useState, type RefObject } from 'react'
import type { ReaderDocBlock } from '../../../api/references'
import {
  clearReaderFocusClasses,
  headingMatchScore,
  normalizeText,
  resolveDirectTargetNode,
} from './readerDomUtils'

export interface ReaderOutlineItem {
  id: string
  label: string
  headingPath: string
  depth: number
  blockId: string
  anchorId: string
  order: number
  citationHits?: number
}

export interface ReaderOutlineEvidenceTarget {
  headingPath?: string
  blockId?: string
  anchorId?: string
  snippet?: string
}

interface UseReaderOutlineArgs {
  open: boolean
  sourcePath: string
  isInlinePresentation: boolean
  defaultOutlineOpen?: boolean
  contentRef: RefObject<HTMLDivElement | null>
  readerBlocks: ReaderDocBlock[]
  evidenceTargets?: ReaderOutlineEvidenceTarget[]
  onManualFocus: () => void
}

interface UseReaderOutlineResult {
  outlineItems: ReaderOutlineItem[]
  outlineOpen: boolean
  activeOutlineId: string
  activeOutlineHeadingPath: string
  hasOutline: boolean
  toggleOutline: () => void
  jumpToOutlineItem: (item: ReaderOutlineItem) => void
}

function normalizeHeadingPath(path: string) {
  return String(path || '')
    .split(' / ')
    .map((item) => item.trim())
    .filter(Boolean)
}

function deriveOutlineItems(readerBlocks: ReaderDocBlock[]): ReaderOutlineItem[] {
  const rows = Array.isArray(readerBlocks) ? [...readerBlocks] : []
  if (rows.length <= 0) return []
  rows.sort((left, right) => {
    const leftOrder = Number(left.order_index || left.line_start || 0)
    const rightOrder = Number(right.order_index || right.line_start || 0)
    return leftOrder - rightOrder
  })

  const headingRows = rows.filter((row) => String(row.kind || '').trim().toLowerCase() === 'heading')
  const sourceRows = headingRows.length > 0
    ? headingRows
    : rows.filter((row, index, list) => {
      const path = String(row.heading_path || '').trim()
      if (!path) return false
      return list.findIndex((candidate) => String(candidate.heading_path || '').trim() === path) === index
    })

  const seen = new Set<string>()
  return sourceRows.flatMap((row, index) => {
    const headingPath = String(row.heading_path || '').trim()
    if (!headingPath) return []
    const blockId = String(row.block_id || '').trim()
    const anchorId = String(row.anchor_id || '').trim()
    if (!blockId && !anchorId) return []
    const key = `${blockId}::${anchorId}::${headingPath}`
    if (seen.has(key)) return []
    seen.add(key)
    const parts = normalizeHeadingPath(headingPath)
    const label = String(row.text || '').trim() || parts[parts.length - 1] || headingPath
    const explicitLevel = Number(row.heading_level || 0)
    const depth = Number.isFinite(explicitLevel) && explicitLevel > 0
      ? Math.max(0, Math.min(5, Math.floor(explicitLevel) - 1))
      : Math.max(0, parts.length - 2)
    return [{
      id: blockId || anchorId || `outline-${index + 1}`,
      label,
      headingPath,
      depth,
      blockId,
      anchorId,
      order: Number(row.order_index || row.line_start || index),
    }]
  })
}

// Scope the snapshot to a single synchronous measurement or jump. A resize,
// a Markdown refresh or a new highlight can move or replace the original nodes.
function outlineHeadings(root: HTMLElement) {
  const headings = new Map<string, HTMLElement[]>()
  for (const node of root.querySelectorAll<HTMLElement>('h1,h2,h3,h4,h5,h6')) {
    const key = normalizeText(node.textContent || '')
    if (!key) continue
    const matches = headings.get(key)
    if (matches) matches.push(node)
    else headings.set(key, [node])
  }
  return headings
}

function chooseHeading(matches: HTMLElement[], item: ReaderOutlineItem) {
  if (matches.length === 1) return matches[0]
  // Identical subsection titles can occur under different parent sections.
  // Only an unambiguous source identity distinguishes those occurrences.
  const same = matches.filter(({ dataset }) => {
    if (item.blockId && dataset.kbBlockId) return dataset.kbBlockId === item.blockId
    return item.anchorId && dataset.kbAnchorId === item.anchorId
  })
  return same.length === 1 ? same[0] : null
}

function resolveOutlineHeadingNode(
  root: HTMLElement,
  readerBlocks: ReaderDocBlock[],
  item: ReaderOutlineItem,
  headings = outlineHeadings(root),
): HTMLElement | null {
  const parts = normalizeHeadingPath(item.headingPath)
  const exactNeedles = [item.label, parts[parts.length - 1] || '']
    .map(normalizeText)
    .filter(Boolean)
  for (const needle of exactNeedles) {
    const exact = headings.get(needle)
    if (exact) return chooseHeading(exact, item)
  }
  const needles = [item.label, parts[parts.length - 1] || '', item.headingPath]
    .map(normalizeText)
    .filter(Boolean)
  let bestHeading: HTMLElement[] | null = null
  let bestScore = 0
  for (const [headingText, matches] of headings) {
    for (const needle of needles) {
      const score = headingMatchScore(needle, headingText)
      if (score > bestScore) {
        bestHeading = matches
        bestScore = score
      }
    }
  }
  if (bestHeading && bestScore >= 0.18) return chooseHeading(bestHeading, item)

  const direct = resolveDirectTargetNode(root, readerBlocks, {
    blockId: item.blockId,
    anchorId: item.anchorId,
    anchorKind: 'heading',
  }).target
  if (direct) return direct

  return (item.blockId
    ? root.querySelector<HTMLElement>(`[data-kb-block-id="${CSS.escape(item.blockId)}"]`)
    : null)
    || (item.anchorId
      ? root.querySelector<HTMLElement>(`[data-kb-anchor-id="${CSS.escape(item.anchorId)}"]`)
      : null)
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

function collectOutlinePositions(
  root: HTMLElement,
  readerBlocks: ReaderDocBlock[],
  outlineItems: ReaderOutlineItem[],
): Array<{ id: string; top: number }> {
  const headings = outlineHeadings(root)
  return outlineItems
    .flatMap((item) => {
      const target = resolveOutlineHeadingNode(root, readerBlocks, item, headings)
      if (!target) return []
      return [{
        id: item.id,
        top: offsetWithinRoot(root, target),
      }]
    })
    .sort((left, right) => left.top - right.top)
}

function scrollOutlineHeadingIntoView(root: HTMLElement, target: HTMLElement) {
  const maxScrollTop = Math.max(0, root.scrollHeight - root.clientHeight)
  const targetTop = offsetWithinRoot(root, target)
  root.scrollTo({
    top: Math.max(0, Math.min(maxScrollTop, targetTop - 28)),
    behavior: 'auto',
  })
}

function attachOutlineCitationHits(
  baseItems: ReaderOutlineItem[],
  readerBlocks: ReaderDocBlock[],
  evidenceTargets?: ReaderOutlineEvidenceTarget[],
): ReaderOutlineItem[] {
  if (baseItems.length <= 0 || !Array.isArray(evidenceTargets) || evidenceTargets.length <= 0) {
    return baseItems
  }
  const blockById = new Map<string, ReaderDocBlock>()
  const blockByAnchor = new Map<string, ReaderDocBlock>()
  for (const blk of readerBlocks || []) {
    const bId = String(blk.block_id || '').trim()
    const aId = String(blk.anchor_id || '').trim()
    if (bId) blockById.set(bId, blk)
    if (aId) blockByAnchor.set(aId, blk)
  }

  const counts = new Map<string, number>()
  const seenTargets = new Set<string>()

  for (const rawTarget of evidenceTargets) {
    const bId = String(rawTarget.blockId || '').trim()
    const aId = String(rawTarget.anchorId || '').trim()
    const matchedBlock = (bId ? blockById.get(bId) : undefined) || (aId ? blockByAnchor.get(aId) : undefined)
    const headingPath = String(rawTarget.headingPath || matchedBlock?.heading_path || '').trim()
    const snippetKey = String(rawTarget.snippet || '').trim().slice(0, 80)
    if (!bId && !aId && !headingPath) continue
    const dedupeKey = `${bId}::${aId}::${headingPath}::${snippetKey}`
    if (seenTargets.has(dedupeKey)) continue
    seenTargets.add(dedupeKey)

    let bestItem: ReaderOutlineItem | null = null
    if (headingPath) {
      const normTarget = headingPath.toLowerCase()
      let bestLen = -1
      for (const item of baseItems) {
        const normItem = item.headingPath.toLowerCase()
        if (normTarget === normItem || normTarget.startsWith(`${normItem} / `)) {
          if (normItem.length > bestLen) {
            bestLen = normItem.length
            bestItem = item
          }
        }
      }
      if (!bestItem) {
        const targetLeaf = normalizeHeadingPath(headingPath).pop()?.toLowerCase() || ''
        if (targetLeaf) {
          bestItem = baseItems.find((item) => (
            item.label.trim().toLowerCase() === targetLeaf
            || (normalizeHeadingPath(item.headingPath).pop()?.toLowerCase() || '') === targetLeaf
          )) || null
        }
      }
    }

    if (!bestItem && matchedBlock) {
      const targetOrder = Number(matchedBlock.order_index ?? matchedBlock.line_start ?? -1)
      if (Number.isFinite(targetOrder) && targetOrder >= 0) {
        for (const item of baseItems) {
          if (item.order <= targetOrder) {
            bestItem = item
          } else {
            break
          }
        }
      }
    }

    if (bestItem) {
      counts.set(bestItem.id, (counts.get(bestItem.id) || 0) + 1)
    }
  }

  if (counts.size <= 0) return baseItems
  return baseItems.map((item) => {
    const hits = counts.get(item.id) || 0
    return hits > 0 ? { ...item, citationHits: hits } : item
  })
}

export function useReaderOutline({
  open,
  sourcePath,
  defaultOutlineOpen,
  contentRef,
  readerBlocks,
  evidenceTargets,
  onManualFocus,
}: UseReaderOutlineArgs): UseReaderOutlineResult {
  const baseOutlineItems = useMemo(() => deriveOutlineItems(readerBlocks), [readerBlocks])
  const outlineItems = useMemo(
    () => attachOutlineCitationHits(baseOutlineItems, readerBlocks, evidenceTargets),
    [baseOutlineItems, evidenceTargets, readerBlocks],
  )
  const initialOutlineOpen = defaultOutlineOpen ?? false
  const [outlineOpen, setOutlineOpen] = useState(() => initialOutlineOpen)
  const [activeOutlineId, setActiveOutlineId] = useState('')

  useEffect(() => {
    if (!open) return
    setOutlineOpen(defaultOutlineOpen ?? false)
  }, [defaultOutlineOpen, open, sourcePath])

  useEffect(() => {
    if (!open) {
      setActiveOutlineId('')
      return
    }
    setActiveOutlineId((current) => (
      current && outlineItems.some((item) => item.id === current)
        ? current
        : (outlineItems[0]?.id || '')
    ))
  }, [open, outlineItems])

  useEffect(() => {
    if (!open) return
    const root = contentRef.current
    if (!root) return
    if (outlineItems.length <= 0) {
      setActiveOutlineId('')
      return
    }

    let measureFrame = 0
    let syncFrame = 0
    let positions: Array<{ id: string; top: number }> = []

    const syncActive = () => {
      syncFrame = 0
      if (positions.length <= 0) return
      const bottomReached = root.scrollTop + root.clientHeight >= root.scrollHeight - 20
      if (bottomReached) {
        const lastId = positions[positions.length - 1]?.id || ''
        if (lastId) {
          setActiveOutlineId((current) => (current === lastId ? current : lastId))
        }
        return
      }

      const probeTop = root.scrollTop + Math.min(148, Math.max(52, root.clientHeight * 0.28))
      let activeIndex = 0
      for (let idx = 0; idx < positions.length; idx += 1) {
        if (positions[idx]!.top > probeTop) break
        activeIndex = idx
      }
      const nextId = positions[activeIndex]?.id || positions[0]?.id || ''
      if (nextId) {
        setActiveOutlineId((current) => (current === nextId ? current : nextId))
      }
    }

    const scheduleSync = () => {
      if (syncFrame) return
      syncFrame = window.requestAnimationFrame(syncActive)
    }

    const measurePositions = () => {
      measureFrame = 0
      positions = collectOutlinePositions(root, readerBlocks, outlineItems)
      scheduleSync()
    }

    const scheduleMeasure = () => {
      if (measureFrame) return
      measureFrame = window.requestAnimationFrame(measurePositions)
    }

    const resizeObserver = typeof ResizeObserver !== 'undefined'
      ? new ResizeObserver(() => {
        scheduleMeasure()
      })
      : null
    const mutationObserver = typeof MutationObserver !== 'undefined'
      ? new MutationObserver(() => {
        scheduleMeasure()
      })
      : null

    root.addEventListener('scroll', scheduleSync, { passive: true })
    window.addEventListener('resize', scheduleMeasure)
    resizeObserver?.observe(root)
    if (root.firstElementChild instanceof HTMLElement) {
      resizeObserver?.observe(root.firstElementChild)
    }
    mutationObserver?.observe(root, {
      childList: true,
      subtree: true,
      characterData: true,
      attributes: true,
    })
    scheduleMeasure()

    return () => {
      root.removeEventListener('scroll', scheduleSync)
      window.removeEventListener('resize', scheduleMeasure)
      resizeObserver?.disconnect()
      mutationObserver?.disconnect()
      if (measureFrame) window.cancelAnimationFrame(measureFrame)
      if (syncFrame) window.cancelAnimationFrame(syncFrame)
    }
  }, [open, contentRef, outlineItems, readerBlocks])

  const jumpToOutlineItem = (item: ReaderOutlineItem) => {
    const root = contentRef.current
    if (!root) return
    const target = resolveOutlineHeadingNode(root, readerBlocks, item)
    if (!target) return
    onManualFocus()
    clearReaderFocusClasses(root)
    target.classList.add('kb-reader-focus')
    setActiveOutlineId(item.id)
    scrollOutlineHeadingIntoView(root, target)
  }

  return {
    outlineItems,
    outlineOpen,
    activeOutlineId,
    activeOutlineHeadingPath: outlineItems.find((item) => item.id === activeOutlineId)?.headingPath || '',
    hasOutline: outlineItems.length > 1,
    toggleOutline: () => setOutlineOpen((current) => !current),
    jumpToOutlineItem,
  }
}
