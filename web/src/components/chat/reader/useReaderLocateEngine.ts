/* eslint-disable react-hooks/set-state-in-effect */

import { useEffect, useRef, useState, type RefObject } from 'react'
import type { ReaderDocBlock } from '../../../api/references'
import { verifyEquationImage } from '../../../api/verifyEquationImage'
import { useT } from '../../../i18n'
import { highlightAdjacentParagraphs } from './readerAdjacentQuote'
import type { ContinuedQuote } from './continuedQuote'
import { findBoundPassage, findParagraphPassage, findTablePassage, markPagePassage, verifiedParagraph } from './readerPagePassage'
import { readerScrollPage, readerTargetPage } from './readerPageMarkers'
import { mixedProseHighlightSeed } from './mixedEquationTarget'
import type {
  ReaderLocateCandidate,
  ReaderLocateResult,
  ReaderLocateResultPrecision,
  ReaderLocateResultStatus,
} from './readerTypes'
import {
  bindVisibleEquationAnchors,
  buildHighlightQueries,
  isTableRowQuote,
  clearReaderFocusClasses,
  clearReaderInlineHits,
  closestReadableBlock,
  equationNumberMatchScore,
  extractEquationNumbers,
  extractFigureNumbers,
  formulaOverlapScore,
  hasFormulaSignal,
  headingCandidates,
  headingMatchScore,
  highlightExactTextInContainer,
  nearbyReadableBlocks,
  normalizeText,
  orderedEquationReaderBlocks,
  readableBlocks,
  resolveDirectTargetNode,
  resolveInlineFormulaTarget,
  resolveRelatedTargetNodes,
  resolveStickyHighlightTarget,
  scrollReaderTargetIntoView,
  snippetMatchScore,
  snippetProbeText,
  tokenizeText,
  visibleEquationBlocks,
} from './readerDomUtils'

interface StickyLocateHighlight {
  paragraph?: ReaderDocBlock
  excerptPage?: number
  continuation?: ContinuedQuote | null
  blockId: string
  anchorId: string
  anchorKind: string
  anchorNumber: number
  headingPath: string
  highlightSeed: string
  highlightQueries: string[]
  relatedBlockIds: string[]
  strictLocate: boolean
}

interface UseReaderLocateEngineArgs {
  imageSha256?: string
  equationTag?: string
  paragraphSha256?: string
  excerptPage?: number
  continuation?: ContinuedQuote | null
  historyScrollTop?: number
  open: boolean
  drawerReady: boolean
  markdown: string
  locateRequestId: number
  sourcePath: string
  strictLocate: boolean
  contentRef: RefObject<HTMLDivElement | null>
  readerBlocks: ReaderDocBlock[]
  alternatives: ReaderLocateCandidate[]
  relatedBlockIds: string[]
  activeAltIndex: number
  setActiveAltIndex: (idx: number) => void
  activeHeadingPath: string
  activeFocusSnippet: string
  activeHighlightSnippet: string
  activeAnchorId: string
  activeBlockId: string
  activeAnchorKind: string
  activeAnchorNumber: number
  activeHitLevel: string
  expectsEquationBinding: boolean
}

function highlightReaderQueries(root: HTMLElement, block: HTMLElement, queries: string[], adjacent = true): HTMLElement | null {
  if (isTableRowQuote(queries[0] || '')) {
    const row = findTablePassage(block.closest('table') || block, queries[0])
    return row ? markPagePassage(row) : null
  }
  for (const [index, query] of queries.entries()) {
    const hit = highlightExactTextInContainer(block, query)
    if (hit) return hit
    if (adjacent && index === 0) {
      const passage = highlightAdjacentParagraphs(root, block, query)
      if (passage) return passage
    }
  }
  return null
}

export function useReaderLocateEngine({
  imageSha256,
  equationTag,
  paragraphSha256,
  excerptPage,
  continuation,
  historyScrollTop,
  open,
  drawerReady,
  markdown,
  locateRequestId,
  sourcePath,
  strictLocate,
  contentRef,
  readerBlocks,
  alternatives,
  relatedBlockIds,
  activeAltIndex,
  setActiveAltIndex,
  activeHeadingPath,
  activeFocusSnippet,
  activeHighlightSnippet,
  activeAnchorId,
  activeBlockId,
  activeAnchorKind,
  activeAnchorNumber,
  activeHitLevel,
  expectsEquationBinding,
}: UseReaderLocateEngineArgs) {
  const { reader_excerpt_missing_page: missingPageHint, reader_equation_changed: changedImageHint,
    reader_paragraph_changed: changedParagraphHint } = useT()
  const stickyLocateHighlightRef = useRef<StickyLocateHighlight | null>(null)
  const lastAutoScrollKeyRef = useRef('')
  // An outline choice owns the viewport until the next citation or document.
  // Continue evaluating any pending evidence without replacing that focus.
  const manualFocusRef = useRef(false)
  useEffect(() => {
    manualFocusRef.current = false
  }, [open, sourcePath, locateRequestId, activeAltIndex, markdown])
  const [locateHint, setLocateHint] = useState('')
  const [locateResult, setLocateResult] = useState<ReaderLocateResult | null>(null)
  const [equationBindingReady, setEquationBindingReady] = useState(false)
  const [equationBindingBoundCount, setEquationBindingBoundCount] = useState(0)

  useEffect(() => {
    if (!open) return
    stickyLocateHighlightRef.current = null
    lastAutoScrollKeyRef.current = ''
    setLocateHint('')
    setLocateResult(null)
    const root = contentRef.current
    if (!root) return
    clearReaderFocusClasses(root)
    clearReaderInlineHits(root)
  }, [open, locateRequestId, sourcePath, contentRef])

  useEffect(() => {
    if (!open || !drawerReady || !markdown) return
    const root = contentRef.current
    if (!root) return
    let raf = 0
    const restoreStickyFocus = (scroll = false) => {
      const sticky = stickyLocateHighlightRef.current
      if (manualFocusRef.current || !sticky || !root.isConnected) return
      const pageHit = sticky.paragraph
        ? findParagraphPassage(root, sticky.paragraph, sticky.highlightSeed)
        : findBoundPassage(root, sticky.excerptPage, sticky.highlightSeed, readerBlocks, sticky.continuation)
      if ((sticky.paragraph || sticky.excerptPage) && !pageHit) return
      const target = pageHit?.target || resolveStickyHighlightTarget(root, readerBlocks, sticky)
      if (!target) return
      const focusedBlock = pageHit?.target || closestReadableBlock(target) || target
      if (focusedBlock.classList.contains('kb-reader-focus')) return

      clearReaderFocusClasses(root)
      focusedBlock.classList.add('kb-reader-focus')
      const inlineFormulaTarget = sticky.anchorKind === 'inline_formula'
        ? resolveInlineFormulaTarget(focusedBlock, sticky.highlightSeed)
        : null
      if (inlineFormulaTarget && inlineFormulaTarget !== focusedBlock) {
        inlineFormulaTarget.classList.add('kb-reader-focus-secondary')
      }
      resolveRelatedTargetNodes(root, readerBlocks, sticky.relatedBlockIds || [], focusedBlock)
        .forEach((node) => node.classList.add('kb-reader-focus-secondary'))
      if (sticky.highlightQueries.length > 0 && !root.querySelector('.kb-reader-inline-hit')) {
        if (pageHit) markPagePassage(pageHit)
        else highlightReaderQueries(root, focusedBlock, sticky.highlightQueries)
      }
      const scrollTarget = inlineFormulaTarget || focusedBlock
      if (scroll) raf = window.requestAnimationFrame(() => {
        if (manualFocusRef.current || !root.isConnected || !scrollTarget.isConnected) return
        scrollReaderTargetIntoView(root, scrollTarget)
      })
    }
    restoreStickyFocus(true)
    // Markdown children can remount after locale/settings hydration without
    // changing the source. Reapply only the verified sticky identity; avoid
    // moving the reader's viewport or reacting to our own highlight edits.
    const observer = new MutationObserver(() => {
      if (!stickyLocateHighlightRef.current || root.querySelector('.kb-reader-focus')) return
      window.cancelAnimationFrame(raf)
      raf = window.requestAnimationFrame(() => restoreStickyFocus())
    })
    observer.observe(root, { childList: true, subtree: true })
    return () => {
      observer.disconnect()
      window.cancelAnimationFrame(raf)
    }
  }, [
    open,
    drawerReady,
    markdown,
    readerBlocks,
    equationBindingReady,
    sourcePath,
    locateRequestId,
    contentRef,
  ])

  useEffect(() => {
    if (!open || !drawerReady) {
      setEquationBindingReady(false)
      setEquationBindingBoundCount(0)
      return
    }
    if (!markdown) {
      setEquationBindingReady(false)
      setEquationBindingBoundCount(0)
      return
    }
    if (!expectsEquationBinding) {
      setEquationBindingReady(true)
      setEquationBindingBoundCount(0)
      return
    }
    setEquationBindingReady(false)
    setEquationBindingBoundCount(0)
  }, [open, drawerReady, markdown, expectsEquationBinding, locateRequestId, sourcePath])

  useEffect(() => {
    if (!open || !drawerReady || !markdown) return
    if (!expectsEquationBinding) return
    const equationBlockCount = orderedEquationReaderBlocks(readerBlocks).length
    if (equationBlockCount <= 0) {
      setEquationBindingReady(true)
      setEquationBindingBoundCount(0)
      return
    }
    let cancelled = false
    let raf = 0
    let timer = 0
    let observer: MutationObserver | null = null
    let lastVisibleCount = -1
    let stablePasses = 0
    // Strict locate may need more time for KaTeX and large markdown to fully render/bind anchors.
    const deadline = Date.now() + (strictLocate ? 6500 : 1600)
    const finalize = (boundCount: number) => {
      if (cancelled) return
      observer?.disconnect()
      window.cancelAnimationFrame(raf)
      window.clearTimeout(timer)
      setEquationBindingBoundCount(boundCount)
      setEquationBindingReady(true)
    }
    const scheduleBind = (delayMs = 0) => {
      if (cancelled) return
      window.cancelAnimationFrame(raf)
      window.clearTimeout(timer)
      const trigger = () => {
        if (cancelled) return
        raf = window.requestAnimationFrame(bind)
      }
      if (delayMs > 0) {
        timer = window.setTimeout(trigger, delayMs)
      } else {
        trigger()
      }
    }
    const bind = () => {
      if (cancelled) return
      const root = contentRef.current
      if (!root) {
        if (Date.now() < deadline) {
          scheduleBind(80)
          return
        }
        finalize(0)
        return
      }
      const boundCount = bindVisibleEquationAnchors(root, readerBlocks)
      const visibleCount = root.querySelectorAll('.katex-display, [data-kb-printed-equation]').length
      const targetBindCount = Math.min(Math.max(0, visibleCount), Math.max(0, equationBlockCount))
      const bindingSatisfied = targetBindCount <= 0 || boundCount >= targetBindCount
      if (visibleCount === lastVisibleCount && bindingSatisfied) {
        stablePasses += 1
      } else {
        stablePasses = 0
      }
      lastVisibleCount = visibleCount
      if (bindingSatisfied && stablePasses >= 1) {
        finalize(boundCount)
        return
      }
      if (Date.now() < deadline) {
        scheduleBind(bindingSatisfied ? 40 : 90)
        return
      }
      finalize(boundCount)
    }
    const root = contentRef.current
    if (root) {
      observer = new MutationObserver(() => {
        if (cancelled) return
        scheduleBind(20)
      })
      observer.observe(root, { childList: true, subtree: true })
    }
    scheduleBind(0)
    return () => {
      cancelled = true
      observer?.disconnect()
      window.cancelAnimationFrame(raf)
      window.clearTimeout(timer)
    }
  }, [
    open,
    drawerReady,
    markdown,
    readerBlocks,
    expectsEquationBinding,
    strictLocate,
    locateRequestId,
    contentRef,
  ])

  useEffect(() => {
    if (!open || !drawerReady || !markdown) return
    if (expectsEquationBinding && !equationBindingReady) return
    let cancelled = false
    let attempts = 0
    let locateRaf = 0
    let scrollRafIds: number[] = []
    let scrollTimerIds: number[] = []
    let retryTimer = 0
    let observer: MutationObserver | null = null
    let userInterruptedAutoScroll = false
    // Strict locate may need more time for KaTeX and large markdown to fully render/bind anchors.
    const deadline = Date.now() + (strictLocate ? 6500 : 1800)
    const scheduleLocate = (delayMs = 0) => {
      if (cancelled) return
      window.cancelAnimationFrame(locateRaf)
      window.clearTimeout(retryTimer)
      const trigger = () => {
        if (cancelled) return
        locateRaf = window.requestAnimationFrame(runLocate)
      }
      if (delayMs > 0) {
        retryTimer = window.setTimeout(trigger, delayMs)
      } else {
        trigger()
      }
    }
    const finishLocate = () => {
      observer?.disconnect()
      window.cancelAnimationFrame(locateRaf)
      window.clearTimeout(retryTimer)
    }
    const clearScheduledScrolls = () => {
      scrollRafIds.forEach((id) => window.cancelAnimationFrame(id))
      scrollTimerIds.forEach((id) => window.clearTimeout(id))
      scrollRafIds = []
      scrollTimerIds = []
    }
    const cancelAutoScrollForUserIntent = () => {
      userInterruptedAutoScroll = true
      clearScheduledScrolls()
    }
    const scheduleReliableScroll = (root: HTMLElement, target: HTMLElement, force = false) => {
      clearScheduledScrolls()
      // An initial, unrequested opening must settle before the user can select text.
      const pulse = (locateRequestId > 0 || activeAltIndex > 0)
        && historyScrollTop === undefined && !window.matchMedia('(prefers-reduced-motion: reduce)').matches
      // During a page-spanning animation scroll events would publish every
      // intermediate page to the PDF pane. Jump to the citation and pulse it
      // there. Keep short, same-page moves smooth.
      const destination = readerTargetPage(root, target, 0) || excerptPage
      const smooth = pulse && Math.abs(target.getBoundingClientRect().top - root.getBoundingClientRect().top) < root.clientHeight
        && (!destination || readerScrollPage(root, 0, destination) === destination)
      if (pulse) {
        target.animate([{ boxShadow: '0 0 0 2px #d99b24' }, { boxShadow: '0 0 0 12px transparent' }],
          { duration: 650, iterations: 2, easing: 'ease-out' })
      }
      const run = () => {
        if (cancelled || userInterruptedAutoScroll || manualFocusRef.current) return
        if (historyScrollTop !== undefined) {
          root.scrollTop = historyScrollTop
          return
        }
        scrollReaderTargetIntoView(root, target, { force, smooth })
      }
      run()
      if (pulse) {
        scrollTimerIds.push(window.setTimeout(run, 720))
        return
      }
      const first = window.requestAnimationFrame(() => {
        run()
        const second = window.requestAnimationFrame(run)
        scrollRafIds.push(second)
      })
      scrollRafIds.push(first)
      const retryDelays = force
        ? [120, 320, 720, 1200, 1800, 2600]
        : [120, 320, 720]
      retryDelays.forEach((delay) => {
        const timer = window.setTimeout(run, delay)
        scrollTimerIds.push(timer)
      })
    }
    const retryLocate = () => {
      if (Date.now() >= deadline) return false
      attempts += 1
      scheduleLocate(Math.min(60 + attempts * 35, 220))
      return true
    }
    const publishLocateResult = (
      status: ReaderLocateResultStatus,
      precision: ReaderLocateResultPrecision,
      hint: string,
      options: { target?: HTMLElement | null; focus?: HTMLElement; repairable?: boolean; reason?: string } = {},
    ) => {
      const target = options.target || null
      const targetBlockId = String(target?.getAttribute('data-kb-block-id') || '').trim()
      const targetAnchorId = String(target?.getAttribute('data-kb-anchor-id') || '').trim()
      const matchedBlock = readerBlocks.find((item) => (
        (targetBlockId && String(item.block_id || '').trim() === targetBlockId)
        || (targetAnchorId && String(item.anchor_id || '').trim() === targetAnchorId)
      ))
      const ok = status !== 'failed'
      const blockPage = Number(matchedBlock?.page_start || matchedBlock?.page_end || 0)
      const physicalPage = readerTargetPage(contentRef.current, options.focus || target, blockPage) || blockPage
      setLocateResult({
        physicalPage: ok && physicalPage > 0 ? physicalPage : undefined,
        locateRequestId,
        sourcePath,
        status,
        precision,
        ok,
        repairable: Boolean(options.repairable || (!ok && strictLocate)),
        strictLocate,
        hint: String(hint || '').trim(),
        reason: String(options.reason || hint || '').trim(),
        activeAltIndex,
        blockId: targetBlockId || (status !== 'source_only' && activeBlockId) || undefined,
        anchorId: targetAnchorId || (status !== 'source_only' && activeAnchorId) || undefined,
        anchorKind: String(matchedBlock?.kind || activeAnchorKind || '').trim() || undefined,
        headingPath: String(matchedBlock?.heading_path || activeHeadingPath || '').trim() || undefined,
      })
    }
    let imageCheck: AbortController | undefined
    const runLocate = async () => {
      if (cancelled || imageCheck) return
      const root = contentRef.current
      if (!root || root.clientHeight <= 0 || root.scrollHeight <= 0) {
        retryLocate()
        return
      }
      if (expectsEquationBinding) bindVisibleEquationAnchors(root, readerBlocks)
      if (!manualFocusRef.current) clearReaderFocusClasses(root)
      clearReaderInlineHits(root)

      const directResolved = resolveDirectTargetNode(root, readerBlocks, {
        blockId: activeBlockId,
        anchorId: activeAnchorId,
        anchorKind: activeAnchorKind,
        evidenceQuote: activeHighlightSnippet || activeFocusSnippet,
      })
      if (imageSha256 || equationTag) {
        const { target, hintBlock: block } = directResolved
        const image = target?.querySelector<HTMLImageElement>('img.kb-md-image')
        const src = image?.src
        if (!image && !equationBindingReady && retryLocate()) return
        imageCheck = new AbortController()
        const verified = strictLocate && src && imageSha256 && equationTag
          && block?.conversion_fallback_kind === 'equation_image'
          && block.equation_tag === equationTag && block.page_start === excerptPage
          && await verifyEquationImage(src, imageSha256, imageCheck)
        if (cancelled) return
        if (!verified || !image || !root.contains(image) || image.src !== src) {
          setLocateHint(changedImageHint)
          publishLocateResult('failed', 'failed', changedImageHint, { repairable: true })
          finishLocate()
          return
        }
      }
      // A non-strict block may be inferred from only one sentence. Give
      // the complete page-bound literal priority over that inferred hint.
      const literal = activeHighlightSnippet || activeFocusSnippet
      const paragraph = strictLocate && paragraphSha256 !== undefined
        ? await verifiedParagraph(readerBlocks, activeBlockId, activeAnchorId, literal, paragraphSha256)
        : null
      if (cancelled) return
      const pageHit = paragraph ? findParagraphPassage(root, paragraph, literal)
        : !strictLocate ? findBoundPassage(root, excerptPage, literal, readerBlocks, continuation) : null
      if (paragraphSha256 !== undefined && (!paragraph || !pageHit)) {
        if ((paragraph || !readerBlocks.length) && retryLocate()) return
        setLocateHint(changedParagraphHint)
        publishLocateResult('failed', 'failed', changedParagraphHint, { repairable: true })
        finishLocate()
        return
      }
      // A page-bound passage must not silently jump to a different page
      // with similar text when the saved edition or its markers changed.
      if (!strictLocate && excerptPage && !pageHit) {
        if (retryLocate()) return
        setLocateHint(missingPageHint)
        publishLocateResult('failed', 'failed', missingPageHint, { repairable: true })
        finishLocate()
        return
      }
      let target: HTMLElement | null = pageHit?.target || directResolved.target
      let headingTarget: HTMLElement | null = null
      const readerBlockHint = directResolved.hintBlock
      const hasDirectIdentityHint = Boolean(
        activeBlockId
        || activeAnchorId
        || String(readerBlockHint?.block_id || '').trim()
        || String(readerBlockHint?.anchor_id || '').trim(),
      )
      const hitLevel = String(activeHitLevel || '').trim().toLowerCase()
      const hasHitLevelContract = hitLevel === 'exact' || hitLevel === 'block' || hitLevel === 'heading'
      const allowHeadingOnlyFallback = Boolean(strictLocate && hitLevel === 'heading')
      const allowFuzzyFallback = !strictLocate
      // If strict locate already resolves the explicit identity (block/anchor),
      // keep primary focus pinned to that block instead of drifting to neighbors.
      const lockPrimaryToDirectIdentity = Boolean(strictLocate && target && hasDirectIdentityHint)
      if (!target && alternatives.length > 1) {
        let resolvedAltIndex = -1
        for (let idx = 0; idx < alternatives.length; idx += 1) {
          if (idx === activeAltIndex) continue
          const alt = alternatives[idx]
          if (!alt || typeof alt !== 'object') continue
          const altBlockId = String(alt.blockId || '').trim()
          const altAnchorId = String(alt.anchorId || '').trim()
          if (!altBlockId && !altAnchorId) continue

          const altResolved = resolveDirectTargetNode(root, readerBlocks, {
            blockId: altBlockId,
            anchorId: altAnchorId,
          })
          if (altResolved.target) {
            resolvedAltIndex = idx
            break
          }
        }
        if (resolvedAltIndex >= 0) {
          setActiveAltIndex(resolvedAltIndex)
          return
        }
      }
      if (!target && hasDirectIdentityHint) {
        if (retryLocate()) return
        setLocateHint(
          strictLocate && allowHeadingOnlyFallback
            ? 'Exact evidence block not found. Falling back to heading locate.'
            : strictLocate
              ? 'Exact evidence block not found. Strict locate stopped before heading fallback.'
              : 'Exact evidence block not found. Falling back to fuzzy locate.',
        )
      }
      if (!target && strictLocate && !allowHeadingOnlyFallback) {
        if (retryLocate()) return
        const hint = hasDirectIdentityHint
          ? (
            hasHitLevelContract
              ? 'Exact evidence block not found. Strict locate stopped before heading fallback.'
              : 'Exact evidence block not found. Strict locate stopped before fuzzy fallback.'
          )
          : 'Strict locate could not resolve an exact evidence block.'
        setLocateHint(hint)
        publishLocateResult('failed', 'failed', hint, { repairable: true })
        finishLocate()
        return
      }
      let usedHeadingFallback = false
      if (!target) {
        const hintHeadingPath = String(readerBlockHint?.heading_path || '').trim()
        const rawHeadingPath = String(activeHeadingPath || hintHeadingPath).trim()
        const headingNeedles = headingCandidates(rawHeadingPath).map(normalizeText).filter(Boolean)
        if (headingNeedles.length > 0) {
          const headings = Array.from(root.querySelectorAll<HTMLElement>('h1,h2,h3,h4,h5,h6'))
          const headingParts = rawHeadingPath
            .split(' / ')
            .map((item) => item.trim())
            .filter(Boolean)
          const exactHeadingNeedles = Array.from(new Set([
            headingParts[headingParts.length - 1] || '',
            headingParts.length > 2 ? headingParts.slice(-2).join(' / ') : '',
          ].map(normalizeText).filter(Boolean)))
          const exactHeading = headings.find((heading) => {
            const text = normalizeText(String(heading.textContent || '').trim())
            return exactHeadingNeedles.some((needle) => text === needle)
          }) || null
          let bestHeading: HTMLElement | null = exactHeading
          let bestHeadingScore = exactHeading ? Number.POSITIVE_INFINITY : 0
          if (!exactHeading) {
            for (const heading of headings) {
              const text = String(heading.textContent || '').trim()
              for (const needle of headingNeedles) {
                const score = headingMatchScore(needle, text)
                if (score > bestHeadingScore) {
                  bestHeading = heading
                  bestHeadingScore = score
                }
              }
            }
          }
          if (bestHeading && bestHeadingScore >= 0.18) {
            headingTarget = bestHeading
          }
        }
          const hintBlockText = String(readerBlockHint?.text || '').trim()
          const focusSeed = String(activeHighlightSnippet || activeFocusSnippet || hintBlockText).trim()
          if (focusSeed && allowFuzzyFallback) {
            const probe = snippetProbeText(focusSeed)
            const hintKind = String(readerBlockHint?.kind || '').trim().toLowerCase()
            const activeAnchorNum = Number.isFinite(Number(activeAnchorNumber || 0))
              ? Math.max(0, Math.floor(Number(activeAnchorNumber || 0)))
              : 0
            const eqNumbersAll = [
              ...extractEquationNumbers(`${activeFocusSnippet} ${activeHeadingPath}`),
              ...extractEquationNumbers(`${hintBlockText} ${hintHeadingPath}`),
            ]
            if (activeAnchorNum > 0 && activeAnchorKind === 'equation') {
              eqNumbersAll.push(activeAnchorNum)
            }
            const hintNumber = Number(readerBlockHint?.number || 0)
            if (Number.isFinite(hintNumber) && hintNumber > 0) {
              eqNumbersAll.push(Math.floor(hintNumber))
            }
            const eqNumbers = Array.from(new Set(eqNumbersAll.filter((item) => Number.isFinite(item) && item > 0)))
            const figNumbersAll = [
              ...extractFigureNumbers(`${activeFocusSnippet} ${activeHeadingPath}`),
              ...extractFigureNumbers(`${hintBlockText} ${hintHeadingPath}`),
            ]
            if (activeAnchorNum > 0 && activeAnchorKind === 'figure') {
              figNumbersAll.push(activeAnchorNum)
            }
            if (Number.isFinite(hintNumber) && hintNumber > 0 && (activeAnchorKind === 'figure' || hintKind === 'figure')) {
              figNumbersAll.push(Math.floor(hintNumber))
            }
            const figNumbers = Array.from(new Set(figNumbersAll.filter((item) => Number.isFinite(item) && item > 0)))
            const preferFormula = Boolean(
            hasFormulaSignal(probe)
            || hasFormulaSignal(hintBlockText)
            || hintKind === 'equation'
            || activeAnchorKind === 'equation'
            )
            const preferFigure = Boolean(activeAnchorKind === 'figure' || hintKind === 'figure' || figNumbers.length > 0)
            if (!target && preferFigure && Array.isArray(readerBlocks) && readerBlocks.length > 0) {
              const figureBlocks = readerBlocks.filter(
                (item) => String(item?.kind || '').trim().toLowerCase() === 'figure',
              )
              let figBlock: ReaderDocBlock | null = null
              if (figureBlocks.length > 0) {
                let best: ReaderDocBlock | null = null
                let bestScore = Number.NEGATIVE_INFINITY
                for (const item of figureBlocks) {
                  const blockNumber = Number(item?.number || 0)
                  const blockText = String(item?.text || '').trim()
                  const blockHeading = String(item?.heading_path || '').trim()
                  let score = 0
                  if (figNumbers.length > 0) {
                    if (Number.isFinite(blockNumber) && figNumbers.includes(Math.floor(blockNumber))) {
                      score += 2.25
                    } else {
                      score -= 1.0
                    }
                  } else {
                    score += 0.42 * snippetMatchScore(probe, blockText)
                    score += 0.28 * headingMatchScore(String(activeHeadingPath || hintHeadingPath || ''), blockHeading)
                  }
                  if (activeAnchorNum > 0 && Number.isFinite(blockNumber) && Math.floor(blockNumber) === activeAnchorNum) {
                    score += 2.4
                  }
                  if (
                    readerBlockHint
                    && String(item?.block_id || '').trim()
                    && String(item?.block_id || '').trim() === String(readerBlockHint?.block_id || '').trim()
                  ) {
                    score += 1.6
                  }
                  if (score > bestScore) {
                    best = item
                    bestScore = score
                  }
                }
                const floor = (figNumbers.length > 0 || activeAnchorNum > 0) ? 0.8 : 0.32
                if (best && bestScore >= floor) {
                  figBlock = best
                }
              }
              if (figBlock) {
                target = root.querySelector<HTMLElement>(`[data-kb-block-id="${CSS.escape(String(figBlock.block_id || '').trim())}"]`)
                if (!target) {
                  target = Array.from(root.querySelectorAll<HTMLElement>('[data-kb-anchor-id]'))
                    .find((node) => String(node.getAttribute('data-kb-anchor-id') || '') === String(figBlock.anchor_id || '').trim()) || null
              }
            }
          }
          const equationBlocks = visibleEquationBlocks(root)
          const blocks = preferFormula
            ? equationBlocks
            : Array.from(root.querySelectorAll<HTMLElement>('p,li,blockquote,pre,code,figcaption,td,th,.katex-display,[data-kb-anchor-kind="figure"]'))
          const allNodes = Array.from(root.querySelectorAll<HTMLElement>('h1,h2,h3,h4,h5,h6,p,li,blockquote,pre,code,figcaption,td,th,.katex-display,[data-kb-anchor-kind="equation"],[data-kb-anchor-kind="figure"]'))
          const nodeIndex = new Map<HTMLElement, number>()
          allNodes.forEach((node, idx) => nodeIndex.set(node, idx))
          const headingIndex = headingTarget ? Number(nodeIndex.get(headingTarget) ?? -1) : -1

          if (!target && eqNumbers.length > 0) {
            let eqNumBest: HTMLElement | null = null
            let eqNumBestScore = 0
            for (const block of blocks) {
              const text = String(block.textContent || '')
              let score = equationNumberMatchScore(text, eqNumbers)
              if (score <= 0) continue
              score += 0.45 * formulaOverlapScore(probe, text)
              score += 0.35 * snippetMatchScore(probe, text)
              if (headingIndex >= 0) {
                const blockIndex = Number(nodeIndex.get(block) ?? -1)
                if (blockIndex >= 0) {
                  const distance = Math.abs(blockIndex - headingIndex)
                  score += Math.max(0, 0.1 - distance * 0.002)
                }
              }
              if (score > eqNumBestScore) {
                eqNumBest = block
                eqNumBestScore = score
              }
            }
            if (eqNumBest && eqNumBestScore >= 0.18) {
              target = eqNumBest
            }
          }

          if (!target) {
            let best: HTMLElement | null = null
            let bestScore = 0
            for (const block of blocks) {
              let score = snippetMatchScore(probe, block.textContent || '')
              if (preferFormula) {
                score += 0.6 * formulaOverlapScore(probe, block.textContent || '')
              }
              if (eqNumbers.length > 0) {
                score += 0.55 * equationNumberMatchScore(block.textContent || '', eqNumbers)
              }
              const blockAnchor = String(block.getAttribute('data-kb-anchor-id') || '').trim()
              if (activeAnchorId && blockAnchor === activeAnchorId) {
                score += 0.9
              }
              if (headingIndex >= 0) {
                const blockIndex = Number(nodeIndex.get(block) ?? -1)
                if (blockIndex >= 0) {
                  const distance = Math.abs(blockIndex - headingIndex)
                  score += Math.max(0, 0.18 - distance * 0.004)
                }
              }
              if (score > bestScore) {
                best = block
                bestScore = score
              }
            }
            const dynamicThreshold = preferFormula
              ? 0.13
              : (tokenizeText(probe).length >= 8 ? 0.12 : 0.09)
            if (best && bestScore >= dynamicThreshold) {
              target = best
            }
          }
        }
      }
      if (!target && (headingTarget && (allowHeadingOnlyFallback || !strictLocate))) {
        target = headingTarget
        usedHeadingFallback = true
      }
      if (!target && allowFuzzyFallback) {
        const anyReadable = root.querySelector<HTMLElement>('h1,h2,h3,p,li,blockquote,.katex-display,[data-kb-anchor-kind="equation"],[data-kb-anchor-kind="figure"]')
        if (anyReadable) {
          target = anyReadable
          setLocateHint((prev) => prev || 'Fuzzy locate fallback used.')
        }
      }
      if (!target) {
        if (retryLocate()) return
        let hint = ''
        if (strictLocate && allowHeadingOnlyFallback) {
          hint = hasDirectIdentityHint
            ? 'Exact and block locate failed. Heading fallback was not found.'
            : 'Heading fallback was not found.'
        } else if (activeFocusSnippet || activeHeadingPath) {
          hint = 'Exact snippet not found. Ask again to generate a finer mapping.'
        }
        if (hint) setLocateHint(hint)
        publishLocateResult('failed', 'failed', hint || 'Reader could not resolve a source location.', {
          repairable: Boolean(strictLocate || hasDirectIdentityHint || activeFocusSnippet || activeHeadingPath),
        })
        finishLocate()
        return
      }

      const anchorKindForLocate = pageHit || target.getAttribute('data-kb-source-prose') === '1'
        ? 'paragraph'
        : String(activeAnchorKind || readerBlockHint?.kind || '').trim().toLowerCase()
      const anchorNumberForLocate = Number.isFinite(Number(activeAnchorNumber || readerBlockHint?.number || 0))
        ? Math.floor(Number(activeAnchorNumber || readerBlockHint?.number || 0))
        : 0
      let nextLocateHint = ''
      const seed = String(activeHighlightSnippet || activeFocusSnippet || readerBlockHint?.text || '').trim()
      const highlightSeed = pageHit ? seed : mixedProseHighlightSeed(target, seed, root)
      const highlightQueries = pageHit ? (pageHit.matched ? [seed] : []) : buildHighlightQueries(highlightSeed, {
        anchorKind: anchorKindForLocate,
        anchorNumber: anchorNumberForLocate,
      })

      let focusedBlock = pageHit?.target || closestReadableBlock(target) || target
      let exactHit: HTMLElement | null = null
      let inlineFormulaHit: HTMLElement | null = null
      let usedNeighbor = false
      if (anchorKindForLocate === 'inline_formula') {
        inlineFormulaHit = resolveInlineFormulaTarget(focusedBlock, highlightSeed)
        if (!inlineFormulaHit && strictLocate && !lockPrimaryToDirectIdentity) {
          for (const neighbor of nearbyReadableBlocks(root, focusedBlock, 1)) {
            const candidate = resolveInlineFormulaTarget(neighbor, highlightSeed)
            if (!candidate) continue
            focusedBlock = closestReadableBlock(neighbor) || neighbor
            inlineFormulaHit = candidate
            usedNeighbor = true
            break
          }
        }
      } else if (anchorKindForLocate !== 'figure' && anchorKindForLocate !== 'equation' && highlightQueries.length > 0) {
        exactHit = pageHit ? markPagePassage(pageHit) : highlightReaderQueries(root, focusedBlock, highlightQueries)
        if (!exactHit && strictLocate && lockPrimaryToDirectIdentity && !isTableRowQuote(highlightSeed)) {
          for (const candidate of readableBlocks(root)) {
            if (candidate === focusedBlock) continue
            const hit = highlightReaderQueries(root, candidate, highlightQueries, false)
            if (!hit) continue
            focusedBlock = closestReadableBlock(candidate) || candidate
            exactHit = hit
            break
          }
        }
        if (!exactHit && strictLocate && !lockPrimaryToDirectIdentity && !isTableRowQuote(highlightSeed)) {
          const maxDistance = anchorKindForLocate === 'equation' ? 1 : 2
          for (const neighbor of nearbyReadableBlocks(root, focusedBlock, maxDistance)) {
            const hit = highlightReaderQueries(root, neighbor, highlightQueries, false)
            if (!hit) continue
            focusedBlock = closestReadableBlock(neighbor) || neighbor
            exactHit = hit
            usedNeighbor = true
            break
          }
        }
      }

      if (!manualFocusRef.current) {
        focusedBlock.classList.add('kb-reader-focus')
        if (inlineFormulaHit && inlineFormulaHit !== focusedBlock) {
          inlineFormulaHit.classList.add('kb-reader-focus-secondary')
        }
        resolveRelatedTargetNodes(root, readerBlocks, relatedBlockIds, focusedBlock)
          .forEach((node) => node.classList.add('kb-reader-focus-secondary'))
      }
      const focusNode = exactHit || inlineFormulaHit || focusedBlock
      stickyLocateHighlightRef.current = {
        excerptPage: pageHit ? excerptPage : undefined,
        continuation: pageHit ? continuation : undefined,
        paragraph: paragraph || undefined,
        blockId: String(focusedBlock.getAttribute('data-kb-block-id') || target.getAttribute('data-kb-block-id') || activeBlockId || readerBlockHint?.block_id || '').trim(),
        anchorId: String(focusedBlock.getAttribute('data-kb-anchor-id') || target.getAttribute('data-kb-anchor-id') || activeAnchorId || readerBlockHint?.anchor_id || '').trim(),
        anchorKind: anchorKindForLocate,
        anchorNumber: anchorNumberForLocate,
        headingPath: String(activeHeadingPath || readerBlockHint?.heading_path || '').trim(),
        highlightSeed,
        highlightQueries: anchorKindForLocate === 'equation' || anchorKindForLocate === 'figure'
          ? []
          : [...highlightQueries],
        relatedBlockIds: [...relatedBlockIds],
        strictLocate,
      }
      const autoScrollKey = `${locateRequestId}::${activeAltIndex}`
      if (!manualFocusRef.current && lastAutoScrollKeyRef.current !== autoScrollKey) {
        lastAutoScrollKeyRef.current = autoScrollKey
        const forceScroll = Boolean(usedHeadingFallback || (!activeFocusSnippet && activeHeadingPath))
        scheduleReliableScroll(root, focusNode, forceScroll)
      }

      if (strictLocate) {
        if (usedHeadingFallback) {
          nextLocateHint = 'Heading-level fallback matched.'
        } else if (exactHit) {
          if (anchorKindForLocate === 'figure') {
            nextLocateHint = 'Exact figure block match.'
          } else {
            nextLocateHint = 'Exact source phrase match.'
          }
        } else if (anchorKindForLocate === 'inline_formula') {
          nextLocateHint = inlineFormulaHit
            ? (usedNeighbor ? 'Neighbor inline formula match.' : 'Inline formula match.')
            : 'Explanation block matched, but inline formula was not found.'
        } else if (anchorKindForLocate === 'figure') {
          nextLocateHint = 'Figure block matched.'
        } else if (anchorKindForLocate === 'equation') {
          nextLocateHint = 'Equation block matched.'
        } else if (highlightQueries.length > 0) {
          nextLocateHint = usedNeighbor ? 'Neighbor evidence block matched, but exact inline phrase was not found.' : 'Evidence block matched, but exact inline phrase was not found.'
        } else {
          nextLocateHint = 'Evidence block matched.'
        }
      } else if (!activeFocusSnippet && activeHeadingPath) {
        nextLocateHint = 'Located by heading.'
      }
      if (nextLocateHint) {
        setLocateHint(nextLocateHint)
      }
      const focusedBlockId = String(focusedBlock.getAttribute('data-kb-block-id') || '').trim()
      const focusedAnchorId = String(focusedBlock.getAttribute('data-kb-anchor-id') || '').trim()
      const directIdentityMatched = Boolean(
        (activeBlockId && focusedBlockId === activeBlockId)
        || (activeAnchorId && focusedAnchorId === activeAnchorId)
        || (hasDirectIdentityHint && target),
      )
      let resultStatus: ReaderLocateResultStatus = 'block'
      let resultPrecision: ReaderLocateResultPrecision = 'block'
      if (pageHit?.matched === false || (!activeFocusSnippet && !activeHeadingPath && !hasDirectIdentityHint)) {
        resultStatus = 'source_only'
        resultPrecision = 'source_only'
      } else if (usedHeadingFallback || (headingTarget && target === headingTarget)) {
        resultStatus = 'section'
        resultPrecision = 'section'
      } else if (exactHit || inlineFormulaHit) {
        resultStatus = 'exact'
        resultPrecision = exactHit ? 'phrase' : 'exact_anchor'
      } else if (
        anchorKindForLocate === 'equation'
        || anchorKindForLocate === 'figure'
        || directIdentityMatched
      ) {
        resultStatus = directIdentityMatched || anchorKindForLocate === 'equation' || anchorKindForLocate === 'figure'
          ? 'exact'
          : 'block'
        resultPrecision = directIdentityMatched || anchorKindForLocate === 'equation' || anchorKindForLocate === 'figure'
          ? 'exact_anchor'
          : 'block'
      } else if (allowFuzzyFallback && (activeFocusSnippet || activeHighlightSnippet)) {
        resultStatus = 'fuzzy'
        resultPrecision = 'fuzzy'
      }
      const effectiveHint = nextLocateHint || (resultStatus === 'source_only'
        ? 'Source opened without a finer locate target.'
        : resultStatus === 'section'
          ? 'Section-level locate matched.'
          : 'Reader locate matched.')
      publishLocateResult(resultStatus, resultPrecision, effectiveHint, {
        target: focusedBlock,
        focus: focusNode,
        repairable: Boolean(strictLocate && (resultStatus === 'fuzzy' || resultStatus === 'section' || resultStatus === 'source_only')),
      })
      finishLocate()
    }
    const root = contentRef.current
    if (root) {
      root.addEventListener('wheel', cancelAutoScrollForUserIntent, { passive: true })
      root.addEventListener('touchstart', cancelAutoScrollForUserIntent, { passive: true })
      root.addEventListener('pointerdown', cancelAutoScrollForUserIntent, { passive: true })
      root.addEventListener('keydown', cancelAutoScrollForUserIntent)
      observer = new MutationObserver(() => {
        if (cancelled) return
        scheduleLocate(20)
      })
      observer.observe(root, {
        childList: true,
        subtree: true,
        attributes: true,
        attributeFilter: ['data-kb-block-id', 'data-kb-anchor-id'],
      })
    }
    scheduleLocate(0)
    return () => {
      cancelled = true
      imageCheck?.abort()
      finishLocate()
      clearScheduledScrolls()
      root?.removeEventListener('wheel', cancelAutoScrollForUserIntent)
      root?.removeEventListener('touchstart', cancelAutoScrollForUserIntent)
      root?.removeEventListener('pointerdown', cancelAutoScrollForUserIntent)
      root?.removeEventListener('keydown', cancelAutoScrollForUserIntent)
    }
  }, [
    historyScrollTop,
    excerptPage,
    continuation,
    missingPageHint,
    imageSha256,
    equationTag,
    paragraphSha256,
    changedParagraphHint,
    changedImageHint,
    open,
    drawerReady,
    markdown,
    locateRequestId,
    activeHeadingPath,
    activeFocusSnippet,
    activeHighlightSnippet,
    activeAltIndex,
    activeAnchorId,
    activeBlockId,
    activeAnchorKind,
    activeAnchorNumber,
    activeHitLevel,
    sourcePath,
    readerBlocks,
    alternatives,
    relatedBlockIds,
    strictLocate,
    expectsEquationBinding,
    equationBindingReady,
    contentRef,
    setActiveAltIndex,
  ])

  return {
    onManualFocus: () => { manualFocusRef.current = true },
    locateHint,
    locateResult,
    equationBindingReady,
    equationBindingBoundCount,
  }
}
