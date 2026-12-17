/* eslint-disable react-hooks/set-state-in-effect */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { MarkdownRenderer } from './MarkdownRenderer'
import { CitationPopover } from './CitationPopover'
import { PaperGuideReaderPanel } from './reader/PaperGuideReaderPanel'
import { useReaderDocument } from './reader/useReaderDocument'
import { PaperGuideReaderShell } from './reader/PaperGuideReaderShell'
import { useReaderSelectionInteractions } from './reader/useReaderSelectionInteractions'
import { continuedQuote, quoteOnPage } from './reader/continuedQuote'
import { useReaderLocateEngine } from './reader/useReaderLocateEngine'
import { useReaderSessionHighlightLayer } from './reader/useReaderSessionHighlightLayer'
import { useReaderOutline, type ReaderOutlineEvidenceTarget } from './reader/useReaderOutline'
import { useReaderPageSync } from './reader/useReaderPageSync'
import { useReaderInlineCitationHover } from './reader/useReaderInlineCitationHover'
import type { ReaderDocResponse } from '../../api/references'
import {
  type CiteDetail,
} from './citationState'
import { useReaderCitationPopover } from './useReaderCitationPopover'
import { useReaderCitationShelf } from './useReaderCitationShelf'
import { useReaderBlockShelf } from './useReaderBlockShelf'
import { useReaderSelectionShelf } from './useReaderSelectionShelf'
import { useReaderHighlightActions } from './useReaderHighlightActions'
import { useReaderHighlightMenu } from './useReaderHighlightMenu'
import { useReaderHighlightUndoShortcut } from './useReaderHighlightUndoShortcut'
import { useReaderEquationShelfActions } from './useReaderEquationShelfActions'
import {
  buildReaderBlockFollowupPrompt,
  useReaderStructuredBlockActions,
} from './useReaderStructuredBlockActions'
import {
  ReaderBlockInspectorModal,
  type ReaderInspectableBlock,
} from './reader/ReaderBlockInspectorModal'
import type { ReaderPinnedBlock } from './reader/ReaderPinnedBlockDock'
import { ReaderInlinePdfPane, type ReaderContentViewMode } from './reader/ReaderInlinePdfPane'
import { useReaderKeyboardShortcuts } from './reader/useReaderKeyboardShortcuts'
import { CrossPaperCompareBoardModal } from './reader/CrossPaperCompareBoardModal'
import { ReaderBacklinksModal } from './reader/ReaderBacklinksModal'
import { ReaderResearchNoteCaptureModal } from './ReaderResearchNoteCaptureModal'
import { fetchPaperBacklinks, type PaperBacklinksResponse } from '../../api/evidenceInsights'
import { type CompareBoardItem, useCompareBoardStore } from '../../stores/compareBoardStore'
import { useSettingsStore } from '../../stores/settingsStore'
import '../../styles/readerPagePreview.css'
import '../../styles/readerInlinePdfView.css'
import {
  buildReaderResearchNoteCapture,
  type ReaderResearchNoteCapture,
} from './readerResearchNoteCapture'
import { useReaderReturnToEvidence } from './useReaderReturnToEvidence'
import { useReaderLocateResultReporting } from './useReaderLocateResultReporting'
import {
  buildReaderSourceLabel,
  useReaderSidePanelNavigation,
} from './useReaderSidePanelNavigation'
import {
  useReaderCandidatePickerState,
  useReaderCandidatePickerSync,
} from './useReaderCandidatePickerState'
import {
  applyReaderDocLocatorResolution,
  buildReaderActiveLocateCandidate,
  buildReaderOpenPayloadViewModel,
} from './readerOpenPayloadViewModel'
import {
  buildReaderLocateStatusViewModel,
} from './readerLocateStatusViewModel'
import { buildReaderLocateCandidateViewModel } from './readerLocateCandidateViewModel'
import type {
  ReaderLocateResult,
  ReaderOpenPayload,
  ReaderSelectionShelfPayload,
  ReaderSessionHighlight,
} from './reader/readerTypes'
import {
  compactLocateHintLabel,
} from './reader/readerDomUtils'
import { useReadingHistory } from './reader/useReadingHistory'
import { useT } from '../../i18n'
import { basenameFromSourcePath } from '../../utils/sourcePath'
export type {
  ReaderLocateCandidate,
  ReaderLocateClaimGroup,
  ReaderLocateTarget,
  ReaderOpenPayload,
  ReaderSessionHighlight,
} from './reader/readerTypes'

interface Props {
  open: boolean
  payload: ReaderOpenPayload | null
  onClose: () => void
  onAppendSelection: (text: string) => void
  presentation?: 'drawer' | 'inline'
  surface?: 'dock' | 'page'
  onCollapse?: () => void
  onOpenStandalone?: () => void
  conversationId?: string
  projectId?: string | null
  messageId?: number | null
  sessionHighlights?: ReaderSessionHighlight[]
  onAddSessionHighlight?: (highlight: ReaderSessionHighlight) => void
  onUpdateSessionHighlight?: (highlight: ReaderSessionHighlight) => void
  onRemoveSessionHighlight?: (highlightId: string) => void
  onLocateResult?: (result: ReaderLocateResult) => void
  onAddSelectionToShelf?: (payload: ReaderSelectionShelfPayload) => void
  onAddCitationToShelf?: (detail: CiteDetail) => void
  onOpenCitationShelf?: () => void
  onNavigateSource?: (payload: ReaderOpenPayload) => void
  documentOverride?: ReaderDocResponse | null
}

function compactReaderEvidenceText(value: string, limit = 180): string {
  const text = String(value || '').replace(/\s+/g, ' ').trim()
  if (!text) return ''
  if (text.length <= limit) return text
  return `${text.slice(0, Math.max(0, limit - 1)).trimEnd()}...`
}

export function PaperGuideReaderDrawer({
  open,
  payload,
  onClose,
  onAppendSelection,
  presentation = 'drawer',
  surface = 'dock',
  onCollapse,
  onOpenStandalone,
  conversationId,
  projectId,
  messageId,
  sessionHighlights = [],
  onAddSessionHighlight,
  onUpdateSessionHighlight,
  onRemoveSessionHighlight,
  onLocateResult,
  onAddSelectionToShelf,
  onAddCitationToShelf,
  onOpenCitationShelf,
  onNavigateSource,
  documentOverride,
}: Props) {
  const S = useT()
  const uiLocale = useSettingsStore((s) => s.uiLocale)
  const contentRef = useRef<HTMLDivElement>(null)
  const [drawerReady, setDrawerReady] = useState(false)
  const [researchNoteCapture, setResearchNoteCapture] = useState<ReaderResearchNoteCapture | null>(null)
  const [inspectorTarget, setInspectorTarget] = useState<ReaderInspectableBlock | null>(null)
  const [pinnedBlock, setPinnedBlock] = useState<ReaderPinnedBlock | null>(null)
  const [viewMode, setViewMode] = useState<ReaderContentViewMode>('markdown')
  useEffect(() => {
    if (typeof window === 'undefined') return undefined
    const effectiveMode: ReaderContentViewMode = open ? viewMode : 'markdown'
    window.dispatchEvent(new CustomEvent('kb:reader-view-mode-change', { detail: { viewMode: effectiveMode } }))
    return () => {
      window.dispatchEvent(new CustomEvent('kb:reader-view-mode-change', { detail: { viewMode: 'markdown' } }))
    }
  }, [open, viewMode])
  const [compareBoardOpen, setCompareBoardOpen] = useState(false)
  const compareBoardItems = useCompareBoardStore((s) => s.items)
  const toggleCompareBoardItem = useCompareBoardStore((s) => s.toggleItem)
  const compareBoardIds = useMemo(() => compareBoardItems.map((item) => item.id), [compareBoardItems])
  const [navigatedPayload, setNavigatedPayload] = useState<ReaderOpenPayload | null>(null)
  const {
    close: closeReaderCitationPopover,
    detail: citationPopoverDetail,
    loading: citationPopoverLoading,
    pinned: citationPopoverPinned,
    position: citationPopoverPos,
    showCitation: showReaderCitation,
  } = useReaderCitationPopover()
  const {
    addCitationToShelf: addReaderCitationToShelf,
    hasCitation: hasReaderCitationInShelf,
  } = useReaderCitationShelf({ onAddCitationToShelf })
  const isInlinePresentation = presentation === 'inline'
  const isPageSurface = isInlinePresentation && surface === 'page'

  useEffect(() => {
    setNavigatedPayload(null)
  }, [payload])

  const effectivePayload = navigatedPayload ?? payload
  const { remember, back, select: recordSelection } = useReadingHistory(open, effectivePayload, contentRef, onNavigateSource ?? setNavigatedPayload, conversationId)
  const effectiveDocumentOverride = navigatedPayload && navigatedPayload.sourcePath !== payload?.sourcePath ? null : documentOverride
  const openPayloadViewModel = useMemo(() => buildReaderOpenPayloadViewModel(effectivePayload), [effectivePayload])
  const {
    activeHitLevel,
    alternatives,
    evidenceAlternatives: payloadEvidenceAlternatives,
    initialAltIndex,
    locateFeedbackKey,
    locateRequestId,
    primaryCandidate,
    relatedBlockIds,
    sourceName,
    sourcePath,
    strictLocate,
    visibleAlternatives,
  } = openPayloadViewModel
  const {
    anchorId,
    anchorKind: primaryAnchorKind,
    blockId,
    headingPath: primaryHeadingPath,
    highlightSnippet: primaryHighlightSnippet,
    snippet: primaryFocusSnippet,
  } = primaryCandidate
  const pinnedParagraph = effectivePayload?.paragraphSha256 !== undefined
  const readerLocatorRequest = useMemo(() => {
    // Relocating by similar text would change the identity saved with this excerpt.
    if (pinnedParagraph) return undefined
    const evidenceQuote = String(primaryHighlightSnippet || primaryFocusSnippet || '').trim()
    if (!(blockId || anchorId || evidenceQuote)) return undefined
    return {
      block_id: blockId || undefined,
      anchor_id: anchorId || undefined,
      anchor_kind: primaryAnchorKind || undefined,
      heading_path: primaryHeadingPath || undefined,
      evidence_quote: evidenceQuote || undefined,
      strict_locate: strictLocate,
    }
  }, [
    anchorId,
    blockId,
    pinnedParagraph,
    primaryAnchorKind,
    primaryFocusSnippet,
    primaryHeadingPath,
    primaryHighlightSnippet,
    strictLocate,
  ])
  const {
    activeAltIndex,
    altChangeSource,
    candidatePickerExpanded,
    setActiveAltIndex,
    setCandidatePickerExpanded,
    toggleCandidatePicker,
  } = useReaderCandidatePickerState({
    locateRequestId,
    open,
    sourcePath,
  })
  const setSystemActiveAltIndex = useCallback((idx: number) => {
    setActiveAltIndex(idx, 'system')
  }, [setActiveAltIndex])
  const setManualActiveAltIndex = useCallback((idx: number) => {
    recordSelection(activeAltIndex, idx)
    setActiveAltIndex(idx, 'manual')
  }, [activeAltIndex, recordSelection, setActiveAltIndex])
  const {
    loading,
    error,
    markdown,
    readerAnchors,
    readerBlocks,
    locatorResolution,
    citeDetails,
    resolvedName,
  } = useReaderDocument({
    open,
    sourcePath,
    sourceName,
    documentOverride: effectiveDocumentOverride,
    locator: readerLocatorRequest,
    verifyRequestId: pinnedParagraph || effectivePayload?.excerptPage ? locateRequestId : undefined,
  })

  const validatedLocateCandidates = useMemo(() => applyReaderDocLocatorResolution({
    alternatives,
    primaryCandidate,
    resolution: locatorResolution,
    strictLocate,
  }), [alternatives, locatorResolution, primaryCandidate, strictLocate])

  const title = resolvedName || sourceName || 'Document reader'
  const {
    addBlockToShelf: addReaderBlockToShelf,
    canAddBlockToShelf: canAddReaderBlockToShelf,
  } = useReaderBlockShelf({
    onAddSelectionToShelf,
    sourceName: title,
    sourcePath,
  })
  const openResearchNoteCapture = useCallback((selectionPayload: ReaderSelectionShelfPayload) => {
    const capture = buildReaderResearchNoteCapture({
      markdown,
      payload: {
        ...selectionPayload,
        conversationId: String(conversationId || selectionPayload.conversationId || '').trim() || undefined,
        projectId: String(projectId || selectionPayload.projectId || '').trim() || undefined,
      },
      readerBlocks,
    })
    if (!capture) return
    setResearchNoteCapture(capture)
  }, [conversationId, markdown, projectId, readerBlocks])
  const {
    addBlockToShelf: addReaderBlockToResearchNote,
    canAddBlockToShelf: canAddReaderBlockToResearchNote,
  } = useReaderBlockShelf({
    onAddSelectionToShelf: openResearchNoteCapture,
    sourceName: title,
    sourcePath,
  })
  const {
    activeAnchorId,
    activeAnchorKind,
    activeAnchorNumber,
    activeBlockId,
    activeFocusSnippet,
    activeHeadingPath,
    activeHighlightSnippet,
    expectsEquationBinding,
  } = useMemo(() => buildReaderActiveLocateCandidate({
    activeAltIndex,
    alternatives: validatedLocateCandidates.alternatives,
    primaryCandidate: validatedLocateCandidates.primaryCandidate,
  }), [
    activeAltIndex,
    validatedLocateCandidates,
  ])

  const excerptPage = activeAltIndex === 0 ? effectivePayload?.excerptPage : undefined
  const excerptEndPage = activeAltIndex === 0 ? effectivePayload?.excerptEndPage : undefined
  const literal = String(activeHighlightSnippet || activeFocusSnippet || '').trim()
  const continuation = useMemo(() => continuedQuote(markdown, excerptPage, excerptEndPage, literal),
    [markdown, excerptPage, excerptEndPage, literal])

  const {
    locateHint,
    locateResult,
    equationBindingReady,
    equationBindingBoundCount,
    onManualFocus,
  } = useReaderLocateEngine({
    imageSha256: activeAltIndex === 0 ? effectivePayload?.locateTarget?.imageSha256 : undefined,
    equationTag: activeAltIndex === 0 ? effectivePayload?.locateTarget?.equationTag : undefined,
    excerptPage,
    continuation,
    paragraphSha256: activeAltIndex === 0 ? effectivePayload?.paragraphSha256 : undefined,
    historyScrollTop: activeAltIndex === (initialAltIndex ?? 0) ? effectivePayload?.historyScrollTop : undefined,
    open,
    drawerReady,
    markdown,
    locateRequestId,
    sourcePath,
    strictLocate,
    contentRef,
    readerBlocks,
    alternatives: validatedLocateCandidates.alternatives,
    relatedBlockIds,
    activeAltIndex,
    setActiveAltIndex: setSystemActiveAltIndex,
    activeHeadingPath,
    activeFocusSnippet,
    activeHighlightSnippet,
    activeAnchorId,
    activeBlockId,
    activeAnchorKind,
    activeAnchorNumber,
    activeHitLevel,
    expectsEquationBinding,
  })

  const returnToEvidence = useReaderReturnToEvidence({
    activeAnchorId,
    activeAnchorKind,
    activeAnchorNumber,
    activeBlockId,
    activeFocusSnippet,
    activeHeadingPath,
    activeHighlightSnippet,
    contentRef,
    locateResult,
    readerBlocks,
    relatedBlockIds,
  })

  useReaderLocateResultReporting({
    activeAltIndex,
    activeAnchorId,
    activeAnchorKind,
    activeBlockId,
    activeHeadingPath,
    error,
    locateFeedbackKey,
    locateRequestId,
    locateResult,
    onLocateResult,
    open,
    sourceName,
    sourcePath,
    strictLocate,
    title,
  })

  const sourceTitleAttr = basenameFromSourcePath(resolvedName || sourceName || sourcePath || title) || title
  const metaLocationText = activeHeadingPath || (S.reader_document_start || 'Document start')
  const evidenceFocusText = compactReaderEvidenceText(activeHighlightSnippet || activeFocusSnippet)
  const bindingStatusText = expectsEquationBinding && !equationBindingReady
    ? `${S.reader_binding_equations || 'Binding equations'}${equationBindingBoundCount > 0 ? ` (${equationBindingBoundCount})` : ''}`
    : ''
  const statusTextFull = String(locateHint || bindingStatusText).trim()
  const statusTextCompactRaw = compactLocateHintLabel(statusTextFull)
  const {
    activeCandidateDistinctKey,
    candidateOptions,
    candidateToggleLabel,
    evidenceAlternatives,
    hasDistinctAlternatives,
    requestedAltIndex,
    shouldAutoExpandCandidatePicker,
  } = useMemo(() => buildReaderLocateCandidateViewModel({
    activeAltIndex,
    altChangeSource,
    alternatives: validatedLocateCandidates.alternatives,
    candidatePickerExpanded,
    evidenceAlternatives: payloadEvidenceAlternatives,
    initialAltIndex,
    locateHint,
    requestedCandidate: validatedLocateCandidates.primaryCandidate,
    S,
    strictLocate,
    title,
    visibleAlternatives,
  }), [
    S,
    activeAltIndex,
    altChangeSource,
    validatedLocateCandidates,
    candidatePickerExpanded,
    initialAltIndex,
    locateHint,
    payloadEvidenceAlternatives,
    strictLocate,
    title,
    visibleAlternatives,
  ])
  const {
    decisionText,
    decisionTitle,
    locateBadges,
  } = useMemo(() => buildReaderLocateStatusViewModel({
    activeAltIndex,
    activeAnchorKind,
    activeHeadingPath,
    activeHitLevel,
    altChangeSource,
    hasDistinctAlternatives,
    locateResult,
    requestedAltIndex,
    S,
    statusTextFull,
    strictLocate,
  }), [
    S,
    activeAltIndex,
    activeAnchorKind,
    activeHeadingPath,
    activeHitLevel,
    altChangeSource,
    hasDistinctAlternatives,
    locateResult,
    requestedAltIndex,
    statusTextFull,
    strictLocate,
  ])
  const statusTextCompact = locateBadges.some((badge) => badge.key === 'result')
    ? ''
    : statusTextCompactRaw

  useReaderCandidatePickerSync({
    payloadKey: openPayloadViewModel,
    requestedAltIndex,
    setActiveAltIndex,
    setCandidatePickerExpanded,
    shouldAutoExpandCandidatePicker,
  })

  useEffect(() => {
    closeReaderCitationPopover()
    setPinnedBlock(null)
  }, [closeReaderCitationPopover, open, sourcePath])

  const handleTogglePinBlock = useCallback((nextPinned: ReaderPinnedBlock) => {
    setPinnedBlock((prev) => (prev && prev.id === nextPinned.id ? null : nextPinned))
  }, [])

  const handleJumpToPinnedBlock = useCallback((pinned: ReaderPinnedBlock) => {
    const root = contentRef.current
    if (!root) return
    const targetEl = (
      (pinned.blockId ? root.querySelector<HTMLElement>(`[data-kb-block-id="${CSS.escape(pinned.blockId)}"]`) : null)
      || (pinned.anchorId ? root.querySelector<HTMLElement>(`[data-kb-anchor-id="${CSS.escape(pinned.anchorId)}"]`) : null)
    )
    if (targetEl) {
      targetEl.scrollIntoView({ behavior: 'smooth', block: 'center' })
    }
  }, [])

  useReaderEquationShelfActions({
    contentRef,
    labels: S,
    markdown,
    onAddSelectionToShelf,
    onAddSelectionToResearchNote: openResearchNoteCapture,
    open,
    readerBlocks,
    sourceName: title,
    sourcePath,
  })

  useReaderStructuredBlockActions({
    contentRef,
    labels: S,
    markdown,
    onAskBlock: onAppendSelection,
    onOpenInspector: setInspectorTarget,
    onTogglePinBlock: handleTogglePinBlock,
    onToggleCompareBlock: toggleCompareBoardItem,
    compareBoardIds,
    open,
    pinnedBlockId: pinnedBlock?.id || '',
    readerBlocks,
    sourceName: title,
    sourcePath,
    uiLocale,
  })

  const unpaginated = activeAltIndex === 0 && pinnedParagraph
  const currentExcerpt = (excerptPage || unpaginated) && locateResult?.locateRequestId === locateRequestId
    && locateResult.sourcePath === sourcePath && locateResult.activeAltIndex === activeAltIndex ? locateResult : null
  const failedNotice = unpaginated ? S.reader_paragraph_changed
    : effectivePayload?.locateTarget?.imageSha256 ? S.reader_equation_changed : S.reader_excerpt_missing_page
  const pageNotice = currentExcerpt?.status === 'failed' ? failedNotice
    : currentExcerpt?.status === 'source_only' ? S.reader_excerpt_missing_text : ''

  const activeLocatedPage = useMemo(() => {
    if (locateResult?.ok && locateResult.physicalPage
      && locateResult.locateRequestId === locateRequestId && locateResult.sourcePath === sourcePath
      && locateResult.activeAltIndex === activeAltIndex) {
      return locateResult.physicalPage
    }
    const matched = (readerBlocks || []).find((blk) => (
      (activeBlockId && blk.block_id === activeBlockId)
      || (activeAnchorId && blk.anchor_id === activeAnchorId)
    ))
    const p = Number(matched?.page_start || matched?.page_end || 0)
    return Number.isFinite(p) && p > 0 ? Math.floor(p) : 1
  }, [activeAltIndex, activeAnchorId, activeBlockId, locateRequestId, locateResult, readerBlocks, sourcePath])

  const {
    currentPage: currentPdfPage,
    maxPage: maxPdfPage,
    hasMultiPage: hasMultiPdfPage,
    jumpToPdfPage,
  } = useReaderPageSync({
    open,
    markdownVisible: viewMode !== 'pdf',
    activeAltIndex,
    sourcePath,
    locateRequestId,
    markdown,
    readerBlocks,
    activeLocatedPage,
    contentRef,
  })

  // A phrase repeated elsewhere in the paper does not authorize a second highlight.
  const pdfPair = currentExcerpt?.status === 'exact' && continuation ? continuation : undefined
  const pdfSnippet = continuation !== undefined ? quoteOnPage(pdfPair, currentPdfPage)
    : excerptPage && (currentPdfPage !== excerptPage || currentExcerpt?.status === 'failed') ? '' : literal

  const openCurrentPdfPagePreview = useCallback(() => {
    if (!sourcePath) return
    const isZh = String(uiLocale || 'zh').toLowerCase().startsWith('zh')
    const snippet = pdfSnippet
    const targetPage = currentPdfPage > 0 ? currentPdfPage : activeLocatedPage
    setInspectorTarget({
      mode: 'pdf',
      sourcePath,
      sourceName: title,
      kind: 'page',
      blockId: activeBlockId || undefined,
      anchorId: activeAnchorId || undefined,
      page: targetPage,
      continuation: pdfPair,
      headingPath: activeHeadingPath || undefined,
      snippet: snippet || undefined,
      followupPrompt: buildReaderBlockFollowupPrompt({
        kind: 'page',
        page: targetPage,
        headingPath: activeHeadingPath || undefined,
        sourceName: title,
        snippet: snippet || activeHeadingPath || title,
        isZh,
      }),
    })
  }, [
    activeAnchorId,
    activeBlockId,
    activeHeadingPath,
    pdfSnippet,
    pdfPair,
    activeLocatedPage,
    currentPdfPage,
    sourcePath,
    title,
    uiLocale,
  ])

  const {
    cancelHoverClose: cancelCitationHoverClose,
    scheduleHoverClose: scheduleCitationHoverClose,
    markPinnedByClick: markCitationPinnedByClick,
  } = useReaderInlineCitationHover({
    open,
    contentRef,
    citeDetails,
    markdown,
    showCitation: showReaderCitation,
    closeCitation: closeReaderCitationPopover,
  })

  const handleReaderCitationClick = useCallback((
    detail: CiteDetail,
    event: Parameters<typeof showReaderCitation>[1],
  ) => {
    markCitationPinnedByClick()
    showReaderCitation(detail, event)
  }, [markCitationPinnedByClick, showReaderCitation])

  const readerMarkdownNode = useMemo(() => (
    <MarkdownRenderer
      content={markdown}
      variant="reader"
      preserveReferenceGroups={Boolean(effectivePayload?.excerptPage)}
      citeDetails={citeDetails}
      onCitationClick={handleReaderCitationClick}
      onCitationAddToShelf={addReaderCitationToShelf}
      onReaderBlockAddToShelf={canAddReaderBlockToShelf ? addReaderBlockToShelf : undefined}
      onReaderBlockAddToResearchNote={canAddReaderBlockToResearchNote ? addReaderBlockToResearchNote : undefined}
      readerAnchors={readerAnchors}
      readerBlocks={readerBlocks}
    />
  ), [
    addReaderBlockToShelf,
    addReaderBlockToResearchNote,
    addReaderCitationToShelf,
    citeDetails,
    effectivePayload?.excerptPage,
    canAddReaderBlockToShelf,
    canAddReaderBlockToResearchNote,
    handleReaderCitationClick,
    markdown,
    readerAnchors,
    readerBlocks,
  ])

  const sourceLabel = buildReaderSourceLabel(title, activeHeadingPath)
  const {
    activeHighlight: activeHighlightAction,
    closeHighlightBubble,
    highlightBubble,
    openHighlightMenuFromClick,
  } = useReaderHighlightMenu({
    contentRef,
    open,
    sessionHighlights,
    sourcePath,
  })
  const {
    addHighlightWithUndo,
    appendActiveHighlight,
    clearHighlightUndoStack,
    removeActiveHighlight,
    removeHighlightWithUndo,
    setActiveHighlightFeedback,
    undoHighlightAction,
  } = useReaderHighlightActions({
    activeHeadingPath,
    activeHighlight: activeHighlightAction,
    conversationId,
    labels: S,
    locateFeedbackKey,
    locateRequestId,
    messageId,
    onAddSessionHighlight,
    onAppendSelection,
    onCloseHighlight: closeHighlightBubble,
    onRemoveSessionHighlight,
    onUpdateSessionHighlight,
    sessionHighlights,
    sourceLabel,
    sourceName,
    sourcePath,
    title,
  })

  const outlineEvidenceTargets = useMemo<ReaderOutlineEvidenceTarget[]>(() => {
    const targets: ReaderOutlineEvidenceTarget[] = []
    const baseCandidates = evidenceAlternatives.length > 0
      ? evidenceAlternatives
      : (validatedLocateCandidates.alternatives.length > 0
        ? validatedLocateCandidates.alternatives
        : [validatedLocateCandidates.primaryCandidate])
    for (const cand of baseCandidates) {
      if (!cand) continue
      const headingPath = String(cand.headingPath || '').trim()
      const bId = String(cand.blockId || '').trim()
      const aId = String(cand.anchorId || '').trim()
      const snippet = String(cand.highlightSnippet || cand.snippet || '').trim()
      if (headingPath || bId || aId) {
        targets.push({ headingPath, blockId: bId, anchorId: aId, snippet })
      }
    }
    const normSrc = String(sourcePath || '').replace(/\\/g, '/').toLowerCase()
    for (const hl of sessionHighlights || []) {
      const hlSrc = String(hl.sourcePath || '').replace(/\\/g, '/').toLowerCase()
      if (normSrc && hlSrc && hlSrc !== normSrc) continue
      const headingPath = String(hl.headingPath || '').trim()
      const bId = String(hl.blockId || '').trim()
      const aId = String(hl.anchorId || '').trim()
      const snippet = String(hl.text || '').trim()
      if (headingPath || bId || aId) {
        targets.push({ headingPath, blockId: bId, anchorId: aId, snippet })
      }
    }
    return targets
  }, [evidenceAlternatives, sessionHighlights, sourcePath, validatedLocateCandidates])

  const {
    outlineItems,
    outlineOpen,
    activeOutlineId,
    hasOutline,
    toggleOutline,
    jumpToOutlineItem,
  } = useReaderOutline({
    open,
    sourcePath,
    isInlinePresentation,
    defaultOutlineOpen: false,
    contentRef,
    readerBlocks,
    evidenceTargets: outlineEvidenceTargets,
    onManualFocus,
  })
  const {
    selection,
    selectionBubble,
    clearSelectionState,
    queueSelectionStateSync,
    appendSelection,
    toggleSelectionHighlight,
  } = useReaderSelectionInteractions({
    open,
    sourcePath,
    markdown,
    locateRequestId,
    headingPath: activeHeadingPath,
    contentRef,
    sessionHighlights,
    onAddSessionHighlight: addHighlightWithUndo,
    onRemoveSessionHighlight: removeHighlightWithUndo,
    onAppendSelection,
    sourceLabel,
  })

  const {
    addActiveHighlightToShelf,
    addActiveHighlightToResearchNote,
    addSelectionToShelf,
    addSelectionToResearchNote,
    canAddSelectionToShelf,
    canAddSelectionToResearchNote,
  } = useReaderSelectionShelf({
    activeAnchorId,
    activeAnchorKind,
    activeBlockId,
    activeHeadingPath,
    activeHighlight: activeHighlightAction,
    onAddSelectionToShelf,
    onAddSelectionToResearchNote: openResearchNoteCapture,
    onClearSelection: clearSelectionState,
    onCloseHighlight: closeHighlightBubble,
    selection,
    selectionBubble,
    sourceName: title,
    sourcePath,
  })

  const resolveReaderBlockPage = useCallback((candBlockId?: string, candAnchorId?: string): number => {
    const matched = (readerBlocks || []).find((blk) => (
      (candBlockId && blk.block_id === candBlockId)
      || (candAnchorId && blk.anchor_id === candAnchorId)
    ))
    const p = Number(matched?.page_start || matched?.page_end || 0)
    return Number.isFinite(p) && p > 0 ? Math.floor(p) : activeLocatedPage
  }, [activeLocatedPage, readerBlocks])

  const openSelectionPdfPreview = useCallback(() => {
    if (!sourcePath) return
    const text = String(selectionBubble?.text || selection || '').trim()
    if (!text) return
    const bId = selectionBubble?.blockId || activeBlockId || undefined
    const aId = selectionBubble?.anchorId || activeAnchorId || undefined
    const page = resolveReaderBlockPage(bId, aId)
    const isZh = String(uiLocale || 'zh').toLowerCase().startsWith('zh')
    setInspectorTarget({
      mode: 'pdf',
      sourcePath,
      sourceName: title,
      kind: 'page',
      blockId: bId,
      anchorId: aId,
      page,
      headingPath: activeHeadingPath || undefined,
      snippet: text,
      followupPrompt: buildReaderBlockFollowupPrompt({
        kind: 'page',
        page,
        headingPath: activeHeadingPath || undefined,
        sourceName: title,
        snippet: text,
        isZh,
      }),
    })
    clearSelectionState(true)
  }, [
    activeAnchorId,
    activeBlockId,
    activeHeadingPath,
    clearSelectionState,
    resolveReaderBlockPage,
    selection,
    selectionBubble,
    sourcePath,
    title,
    uiLocale,
  ])

  const openActiveHighlightPdfPreview = useCallback(() => {
    if (!sourcePath || !activeHighlightAction) return
    const text = String(activeHighlightAction.text || '').trim()
    if (!text) return
    const bId = activeHighlightAction.blockId || activeBlockId || undefined
    const aId = activeHighlightAction.anchorId || activeAnchorId || undefined
    const page = resolveReaderBlockPage(bId, aId)
    const isZh = String(uiLocale || 'zh').toLowerCase().startsWith('zh')
    setInspectorTarget({
      mode: 'pdf',
      sourcePath,
      sourceName: title,
      kind: 'page',
      blockId: bId,
      anchorId: aId,
      page,
      headingPath: activeHighlightAction.headingPath || activeHeadingPath || undefined,
      snippet: text,
      followupPrompt: buildReaderBlockFollowupPrompt({
        kind: 'page',
        page,
        headingPath: activeHighlightAction.headingPath || activeHeadingPath || undefined,
        sourceName: title,
        snippet: text,
        isZh,
      }),
    })
    closeHighlightBubble()
  }, [
    activeAnchorId,
    activeBlockId,
    activeHeadingPath,
    activeHighlightAction,
    closeHighlightBubble,
    resolveReaderBlockPage,
    sourcePath,
    title,
    uiLocale,
  ])

  const matchedCitationLibraryPath = useMemo(() => {
    if (!citationPopoverDetail) return ''
    const st = String(citationPopoverDetail.libraryMatchStatus || '').trim().toLowerCase()
    const mPath = String(citationPopoverDetail.libraryMatchPath || '').trim()
    if (st !== 'in_library' || !mPath) return ''
    if (sourcePath && mPath.replace(/\\/g, '/').toLowerCase() === sourcePath.replace(/\\/g, '/').toLowerCase()) {
      return ''
    }
    return mPath
  }, [citationPopoverDetail, sourcePath])

  const handleOpenMatchedLibraryReference = useCallback((detail: CiteDetail) => {
    const mPath = String(detail.libraryMatchPath || '').trim()
    if (!mPath) return
    const mTitle = String(detail.libraryMatchTitle || detail.title || basenameFromSourcePath(mPath) || '').trim()
    const nextPayload: ReaderOpenPayload = {
      sourcePath: mPath,
      sourceName: mTitle || undefined,
      locateRequestId: Date.now(),
    }
    closeReaderCitationPopover()
    if (onNavigateSource) {
      onNavigateSource(nextPayload)
    } else {
      setNavigatedPayload(nextPayload)
    }
  }, [closeReaderCitationPopover, onNavigateSource])

  const handleHighlightMenuClick = useCallback((
    event: Parameters<typeof openHighlightMenuFromClick>[0],
  ) => {
    openHighlightMenuFromClick(event, () => clearSelectionState(true))
  }, [clearSelectionState, openHighlightMenuFromClick])

  const handleContentScroll = useCallback(() => {
    remember()
    queueSelectionStateSync()
    closeHighlightBubble()
  }, [closeHighlightBubble, queueSelectionStateSync, remember])

  useEffect(() => {
    clearHighlightUndoStack()
  }, [clearHighlightUndoStack, open, sourcePath])

  const [backlinksData, setBacklinksData] = useState<PaperBacklinksResponse | null>(null)
  const [backlinksOpen, setBacklinksOpen] = useState(false)

  useEffect(() => {
    if (!open || !sourcePath) {
      setBacklinksData(null)
      return
    }
    let cancelled = false
    fetchPaperBacklinks(sourcePath)
      .then((res) => {
        if (!cancelled) setBacklinksData(res)
      })
      .catch(() => {
        if (!cancelled) setBacklinksData(null)
      })
    return () => {
      cancelled = true
    }
  }, [open, sourcePath, researchNoteCapture])

  useReaderHighlightUndoShortcut({
    enabled: open,
    onUndo: undoHighlightAction,
    successLabel: S.reader_undo_complete || 'Undone',
  })

  useReaderSessionHighlightLayer({
    open,
    drawerReady,
    markdown,
    contentRef,
    readerBlocks,
    sessionHighlights,
  })

  const {
    hasEvidenceNav,
    activeEvidenceLabel,
    canGoPrevEvidence,
    canGoNextEvidence,
    evidencePositionLabel,
    goPrevEvidence,
    goNextEvidence,
    hasHighlights,
    highlightsOpen,
    activeHighlightId,
    toggleHighlights,
    jumpToSessionHighlight,
    removeSessionHighlight,
    outlineToggleLabel,
    highlightsToggleLabel,
  } = useReaderSidePanelNavigation({
    activeAltIndex,
    alternatives,
    contentRef,
    evidenceAlternatives,
    isPageSurface,
    onRemoveSessionHighlight: removeHighlightWithUndo,
    open,
    outlineOpen,
    readerBlocks,
    sessionHighlights,
    setActiveAltIndex: setManualActiveAltIndex,
    sourcePath,
    title,
    S,
  })

  useEffect(() => {
    if (!open) {
      setDrawerReady(false)
      return
    }
    if (isInlinePresentation) {
      setDrawerReady(true)
      return
    }
    if (drawerReady) return
    // Fallback: some environments may not reliably emit Drawer.afterOpenChange.
    const timer = window.setTimeout(() => {
      setDrawerReady(true)
    }, 240)
    return () => {
      window.clearTimeout(timer)
    }
  }, [open, drawerReady, locateRequestId, sourcePath, isInlinePresentation])

  useReaderKeyboardShortcuts({
    enabled: open,
    modalBlocking: Boolean(inspectorTarget || researchNoteCapture || compareBoardOpen || backlinksOpen),
    hasSourcePath: Boolean(sourcePath),
    viewMode,
    onChangeViewMode: setViewMode,
    canGoNextEvidence,
    canGoPrevEvidence,
    onGoNextEvidence: goNextEvidence,
    onGoPrevEvidence: goPrevEvidence,
    hasOutline,
    onToggleOutline: toggleOutline,
    onReturnToEvidence: returnToEvidence,
  })

  const panel = (
    <PaperGuideReaderPanel
      metaLocationText={metaLocationText}
      activeHeadingPath={activeHeadingPath}
      evidenceFocusText={evidenceFocusText}
      locateBadges={locateBadges}
      statusTextCompact={statusTextCompact}
      statusTextFull={statusTextFull}
      pageNotice={pageNotice}
      decisionText={decisionText}
      decisionTitle={decisionTitle}
      selectionText={selection}
      hasOutline={hasOutline}
      outlineOpen={outlineOpen}
      outlineItems={outlineItems}
      activeOutlineId={activeOutlineId}
      hasHighlights={hasHighlights}
      highlightsOpen={highlightsOpen}
      highlightItems={sessionHighlights}
      activeHighlightId={activeHighlightId}
      hasEvidenceNav={hasEvidenceNav}
      evidencePositionLabel={evidencePositionLabel}
      activeEvidenceLabel={activeEvidenceLabel}
      canGoPrevEvidence={canGoPrevEvidence}
      canGoNextEvidence={canGoNextEvidence}
      hasDistinctAlternatives={hasDistinctAlternatives}
      candidatePickerExpanded={candidatePickerExpanded}
      outlineToggleLabel={outlineToggleLabel}
      highlightsToggleLabel={highlightsToggleLabel}
      candidateToggleLabel={candidateToggleLabel}
      candidateOptions={candidateOptions}
      activeCandidateDistinctKey={activeCandidateDistinctKey}
      onToggleOutline={toggleOutline}
      onSelectOutline={jumpToOutlineItem}
      onToggleHighlights={toggleHighlights}
      onSelectHighlight={jumpToSessionHighlight}
      onRemoveHighlight={removeSessionHighlight}
      onGoPrevEvidence={goPrevEvidence}
      onGoNextEvidence={goNextEvidence}
      onToggleCandidatePicker={toggleCandidatePicker}
      onSelectCandidate={setManualActiveAltIndex}
      onReadingBack={back}
      onReturnToEvidence={returnToEvidence}
      returnToEvidenceLabel={S.reader_return_to_evidence || 'Back to evidence'}
      returnToEvidenceTitle={S.reader_return_to_evidence_title || 'Return to the located evidence'}
      onOpenPdfPage={sourcePath ? openCurrentPdfPagePreview : undefined}
      openPdfPageLabel={
        currentPdfPage > 0
          ? `${S.reader_open_pdf_page || 'PDF Page'} · p.${currentPdfPage}`
          : (S.reader_open_pdf_page || 'PDF Page')
      }
      openPdfPageTitle={S.reader_open_pdf_page_title || 'Compare against the original PDF page'}
      currentPdfPage={currentPdfPage}
      maxPdfPage={maxPdfPage}
      onJumpToPdfPage={hasMultiPdfPage ? jumpToPdfPage : undefined}
      pinnedBlock={pinnedBlock}
      onJumpToPinnedBlock={handleJumpToPinnedBlock}
      onOpenPinnedPdf={setInspectorTarget}
      onUnpinBlock={() => setPinnedBlock(null)}
      viewMode={viewMode}
      onChangeViewMode={sourcePath ? setViewMode : undefined}
      inlinePdfNode={sourcePath && viewMode !== 'markdown' ? (
        <ReaderInlinePdfPane
          sourcePath={sourcePath}
          page={currentPdfPage > 0 ? currentPdfPage : activeLocatedPage}
          anchorPage={activeLocatedPage}
          continuation={pdfPair}
          highlightText={pdfSnippet}
          onPageChange={(nextPage) => { jumpToPdfPage(nextPage) }}
          compact={viewMode === 'split'}
        />
      ) : null}
      compareBoardCount={compareBoardItems.length}
      onOpenCompareBoard={() => setCompareBoardOpen(true)}
      backlinksCount={Number(backlinksData?.total_count || 0)}
      onOpenBacklinks={() => setBacklinksOpen(true)}
      loading={loading}
      error={error}
      hasMarkdown={Boolean(markdown)}
      selectionBubble={selectionBubble}
      highlightBubble={highlightBubble}
      activeHighlightFeedback={String(activeHighlightAction?.feedback || '')}
      onToggleSelectionHighlight={toggleSelectionHighlight}
      onAddSelectionToShelf={canAddSelectionToShelf ? addSelectionToShelf : undefined}
      onAddSelectionToResearchNote={canAddSelectionToResearchNote ? addSelectionToResearchNote : undefined}
      onOpenSelectionPdf={sourcePath ? openSelectionPdfPreview : undefined}
      onRemoveActiveHighlight={removeActiveHighlight}
      onAddActiveHighlightToShelf={addActiveHighlightToShelf}
      onAddActiveHighlightToResearchNote={addActiveHighlightToResearchNote}
      onOpenActiveHighlightPdf={sourcePath ? openActiveHighlightPdfPreview : undefined}
      onSetActiveHighlightFeedback={onUpdateSessionHighlight ? setActiveHighlightFeedback : undefined}
      onAskActiveHighlight={appendActiveHighlight}
      onAskSelection={appendSelection}
      isInlinePresentation={isInlinePresentation}
      isPageSurface={isPageSurface}
      contentRef={contentRef}
      onContentClick={handleHighlightMenuClick}
      onContentMouseUp={queueSelectionStateSync}
      onContentKeyUp={queueSelectionStateSync}
      onContentScroll={handleContentScroll}
    >
      {readerMarkdownNode}
    </PaperGuideReaderPanel>
  )
  const citationPopoverInShelf = hasReaderCitationInShelf(citationPopoverDetail)

  return (
    <PaperGuideReaderShell
      open={open}
      isInlinePresentation={isInlinePresentation}
      isSplitMode={viewMode === 'split'}
      surface={surface}
      title={title}
      titleTooltip={sourceTitleAttr || title}
      onClose={onClose}
      onCollapse={onCollapse}
      onOpenStandalone={onOpenStandalone}
      openStandaloneLabel={S.reader_open_window || 'Open window'}
      collapseLabel={S.reader_fold || 'Fold'}
      closeLabel={S.shelf_close || 'Close'}
      onAfterOpenChange={setDrawerReady}
    >
      {panel}
      <CitationPopover
        pinned={citationPopoverPinned}
        detail={citationPopoverDetail}
        position={citationPopoverPos}
        loading={citationPopoverLoading}
        guideLoading={false}
        inShelf={citationPopoverInShelf}
        onClose={closeReaderCitationPopover}
        onAddToShelf={addReaderCitationToShelf}
        onOpenShelf={() => onOpenCitationShelf?.()}
        onOpenReader={handleOpenMatchedLibraryReference}
        onStartGuide={() => {}}
        onMouseEnter={cancelCitationHoverClose}
        onMouseLeave={scheduleCitationHoverClose}
        showOpenReaderAction={Boolean(matchedCitationLibraryPath)}
        showStartGuideAction={false}
      />
      <ReaderResearchNoteCaptureModal
        open={Boolean(researchNoteCapture)}
        capture={researchNoteCapture}
        conversationId={conversationId}
        projectId={projectId}
        onClose={() => setResearchNoteCapture(null)}
      />
      <ReaderBlockInspectorModal
        target={inspectorTarget}
        onClose={() => setInspectorTarget(null)}
        onSendToChat={onAppendSelection}
      />
      <ReaderBacklinksModal
        open={backlinksOpen}
        data={backlinksData}
        onClose={() => setBacklinksOpen(false)}
        onJumpToPage={hasMultiPdfPage ? jumpToPdfPage : undefined}
      />
      <CrossPaperCompareBoardModal
        open={compareBoardOpen}
        uiLocale={uiLocale}
        onClose={() => setCompareBoardOpen(false)}
        onInspectPdf={setInspectorTarget}
        onOpenPaper={(item: CompareBoardItem) => {
          const nextPayload: ReaderOpenPayload = {
            sourcePath: item.sourcePath,
            sourceName: item.sourceName,
            blockId: item.blockId,
            anchorId: item.anchorId,
            headingPath: item.headingPath,
            snippet: item.snippet,
            locateRequestId: Date.now(),
          }
          setCompareBoardOpen(false)
          if (onNavigateSource) {
            onNavigateSource(nextPayload)
          } else {
            setNavigatedPayload(nextPayload)
          }
        }}
        onSendToChat={onAppendSelection}
      />
    </PaperGuideReaderShell>
  )
}
