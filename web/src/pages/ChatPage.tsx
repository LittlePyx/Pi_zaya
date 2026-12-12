import { Suspense, lazy, useCallback, useDeferredValue, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { Button, message, Typography } from 'antd'
import { useLocation, useNavigate } from 'react-router-dom'
import { useChatStore } from '../stores/chatStore'
import { useSettingsStore } from '../stores/settingsStore'
import { useOnboardingStore } from '../stores/onboardingStore'
import { MessageList, type ShelfActivityState } from '../components/chat/MessageList'
import { ChatInput } from '../components/chat/ChatInput'
import { ChatActivityStrip } from '../components/chat/ChatActivityStrip'
import { ChatConnectionAlert } from '../components/chat/ChatWorkspaceStatus'
import { ReaderWorkspaceDock } from '../components/chat/ReaderWorkspaceDock'

const PaperGuideReaderDrawer = lazy(() =>
  import('../components/chat/PaperGuideReaderDrawer').then((m) => ({ default: m.PaperGuideReaderDrawer })),
)
const ProjectActionCenter = lazy(() =>
  import('../components/chat/ProjectActionCenter').then((m) => ({ default: m.ProjectActionCenter })),
)
const EvidenceMatrixWorkspace = lazy(() =>
  import('../components/chat/EvidenceMatrixWorkspace').then((m) => ({ default: m.EvidenceMatrixWorkspace })),
)
const ResearchBriefWorkspace = lazy(() =>
  import('../components/chat/ResearchBriefWorkspace').then((m) => ({ default: m.ResearchBriefWorkspace })),
)
const ResearchGapWorkspace = lazy(() =>
  import('../components/chat/ResearchGapWorkspace').then((m) => ({ default: m.ResearchGapWorkspace })),
)
import { restoreShelfItems } from '../components/chat/citeShelfStorage'
import { useChatPerfSnapshot } from '../components/chat/useChatPerfSnapshot'
import { useExternalSupplementMode } from '../components/chat/useExternalSupplementMode'
import { useLocalSemanticRetrieval } from '../components/chat/useLocalSemanticRetrieval'
import { useReasoningMode } from '../components/chat/useReasoningMode'
import { resolveQueryScope, useChatSendFlow } from '../components/chat/useChatSendFlow'
import { useChatTimeline } from '../components/chat/useChatTimeline'
import { useChatUploadFlow } from '../components/chat/useChatUploadFlow'
import { useChatActivityItems, useChatWorkspaceChrome } from '../components/chat/useChatWorkspaceChrome'
import { useReaderWorkspaceActions } from '../components/chat/useReaderWorkspaceActions'
import { useReaderDock } from '../components/chat/useReaderDock'
import { useSelectedResearchContext } from '../components/chat/useSelectedResearchContext'
import { useReaderSessionHighlights } from '../components/chat/reader/useReaderSessionHighlights'
import { useReaderLocateRepair } from '../components/chat/reader/useReaderLocateRepair'
import { buildResearchContext } from '../components/chat/researchContext'
import { useResearchContextAttrs } from '../components/chat/researchContextAttrs'
import type { SelectedResearchContextPack } from '../components/chat/researchContextPack'
import { dispatchOpenSettings, type ApiSettingsTarget } from '../components/layout/settingsEvents'
import { chatApi, type ProjectResearchStatusAction, type QueryScope } from '../api/chat'
import { ModelRecovery } from '../components/chat/ModelRecovery'
import { runLocalEvidenceTurn } from '../api/localEvidenceTurn'
import type { CiteShelfItem } from '../components/chat/citationState'
import { useT } from '../i18n'
import { internalDebugBrowserEnabled } from '../utils/internalDebug'
import { EVIDENCE_MATRIX_WORKSPACE_ENABLED } from '../utils/featureFlags'

const { Text } = Typography

const HISTORY_PAGE_SIZE = 24
const LIVE_WINDOW = 16
const HIDDEN_PROJECT_ACTION_TARGETS = EVIDENCE_MATRIX_WORKSPACE_ENABLED ? [] : ['evidence_matrix']

function loadChatDebugPanelEnabled() {
  return internalDebugBrowserEnabled()
}

export default function ChatPage() {
  const S = useT()
  const location = useLocation()
  const navigate = useNavigate()
  const messages = useChatStore((s) => s.messages)
  const conversationLoading = useChatStore((s) => s.conversationLoading)
  const messagesLoadingMore = useChatStore((s) => s.messagesLoadingMore)
  const messagesHasMoreBefore = useChatStore((s) => s.messagesHasMoreBefore)
  const loadOlderMessages = useChatStore((s) => s.loadOlderMessages)
  const generation = useChatStore((s) => s.generation)
  const refs = useChatStore((s) => s.refs)
  const activeConvId = useChatStore((s) => s.activeConvId)
  const activeProjectId = useChatStore((s) => s.activeProjectId)
  const activeConversation = useChatStore((s) => s.activeConversation)
  const projects = useChatStore((s) => s.projects)
  const selectProject = useChatStore((s) => s.selectProject)
  const createConversation = useChatStore((s) => s.createConversation)
  const createPaperGuideConversation = useChatStore((s) => s.createPaperGuideConversation)
  const refreshActiveConversationLocale = useChatStore((s) => s.refreshActiveConversationLocale)
  const loadSidebarData = useChatStore((s) => s.loadSidebarData)
  const guideBindings = useChatStore((s) => s.guideBindings)
  const uploadItems = useChatStore((s) => s.uploadItems)
  const pendingImages = useChatStore((s) => s.pendingImages)
  const uploading = useChatStore((s) => s.uploading)
  const removePendingImage = useChatStore((s) => s.removePendingImage)
  const cancelGen = useChatStore((s) => s.cancelGeneration)
  const settings = useSettingsStore()
  const onboardingStatus = useOnboardingStore((s) => s.status)
  const liveRunning = Boolean(generation)
  const firstRunQuestions = useMemo(() => [
    S.first_run_question_overview,
    S.first_run_question_evidence,
    S.first_run_question_limitations,
  ], [S])
  const { mode: externalSupplementMode, setMode: setExternalSupplementMode } = useExternalSupplementMode(activeConvId)
  const { mode: reasoningMode, setMode: setReasoningMode } = useReasoningMode(activeConvId)
  const localSemanticRetrieval = useLocalSemanticRetrieval()
  const {
    readerOpen,
    readerPayload,
    readerOpenRef,
    readerPayloadRef,
    openReaderDock,
    closeReader,
    resetReaderDock,
    rightDockCollapsed,
    rightDockPanel,
    setRightDockPanel,
    showDockPanel,
    collapseRightDock,
    toggleRightDockCollapsed,
    desktopReaderEligible,
    rightDockResizing,
    rightDockStyle,
    splitLayoutRef,
    rightDockResizeGuideRef,
    beginRightDockResize,
    handleRightDockResizeMove,
    commitRightDockResize,
    cancelRightDockResize,
  } = useReaderDock()
  const {
    activeReaderSessionHighlights,
    activeReaderSessionHighlightsRef,
    addReaderSessionHighlight,
    removeReaderSessionHighlight,
    updateReaderSessionHighlight,
  } = useReaderSessionHighlights({
    activeConversationId: activeConvId,
    readerPayload,
  })
  const {
    readerLocateResults,
    sourceQualityRefreshToken,
    nextReaderLocateRequestId,
    registerReaderLocateRequest,
    resetReaderLocateRepair,
    handleReaderLocateResult,
  } = useReaderLocateRepair({
    activeConversationId: activeConvId,
    readerOpenRef,
    readerPayloadRef,
    openReaderDock,
  })
  const [queryScope, setQueryScope] = useState<QueryScope>('library')
  const queryScopeConversationRef = useRef('')
  const [shelfActivity, setShelfActivity] = useState<ShelfActivityState>({ summary: false, repair: false, autoRepair: false, background: false, count: 0 })
  const [researchNotesCount, setResearchNotesCount] = useState(0)
  const [debugPanelEnabled] = useState(loadChatDebugPanelEnabled)
  const debugSnapshot = useChatPerfSnapshot(debugPanelEnabled)
  const [shelfDockTarget, setShelfDockTarget] = useState<HTMLDivElement | null>(null)
  const [researchNotesDockTarget, setResearchNotesDockTarget] = useState<HTMLDivElement | null>(null)
  const [projectMatrixLaunch, setProjectMatrixLaunch] = useState<{
    projectId: string
    matrixId: string
    tab: 'matrix' | 'comparisons'
    seedItems: CiteShelfItem[]
  } | null>(null)
  const [projectBriefLaunch, setProjectBriefLaunch] = useState<{
    projectId: string
    matrixId: string
    briefId: string
    seedItems: CiteShelfItem[]
  } | null>(null)
  const [projectGapId, setProjectGapId] = useState('')
  const eventTokenRef = useRef(1)
  const timelineScrollRestoreTopRef = useRef<number | null>(null)
  const projectStatusId = useMemo(
    () => String(new URLSearchParams(location.search).get('project_status') || '').trim(),
    [location.search],
  )
  const projectStatusName = useMemo(
    () => projects.find((project) => project.id === projectStatusId)?.name || '',
    [projectStatusId, projects],
  )
  const projectJourneyId = useMemo(
    () => String(new URLSearchParams(location.search).get('project_journey') || '').trim(),
    [location.search],
  )
  const projectJourneyName = useMemo(
    () => projects.find((project) => project.id === projectJourneyId)?.name || '',
    [projectJourneyId, projects],
  )
  const activeGuideBinding = useMemo(() => {
    const convId = String(activeConvId || '').trim()
    return convId ? guideBindings?.[convId] : undefined
  }, [activeConvId, guideBindings])
  const researchContext = useMemo(() => buildResearchContext({
    activeConvId,
    activeProjectId,
    activeConversation,
    guideBinding: activeGuideBinding,
    readerOpen,
    readerPayload,
    settingsLoaded: settings.loaded,
    hasTextApiKey: settings.hasTextApiKey,
    hasVisionApiKey: settings.hasVisionApiKey,
    visionUsesTextFallback: settings.visionUsesTextFallback,
    readiness: settings.llmReadiness,
    pendingImageCount: pendingImages.length,
  }), [
    activeConvId,
    activeConversation,
    activeGuideBinding,
    activeProjectId,
    pendingImages.length,
    readerOpen,
    readerPayload,
    settings.hasTextApiKey,
    settings.hasVisionApiKey,
    settings.loaded,
    settings.llmReadiness,
    settings.visionUsesTextFallback,
  ])
  const shelfProjectId = researchContext.shelfProjectId || null
  const shelfProjectScope = researchContext.shelfScope
  const switchToBasketScope = useCallback(() => {
    setQueryScope('basket')
  }, [])
  const {
    currentSelectedResearchContext,
    selectedResearchContextKeys,
    handleResearchContextPackChange,
    clearSelectedResearchContext,
    clearSelectedResearchContextIfCurrent,
  } = useSelectedResearchContext({
    activeConversationId: activeConvId,
    shelfProjectId,
    shelfScope: shelfProjectScope,
    onBasketContextReady: switchToBasketScope,
  })
  const previousShelfProjectScopeRef = useRef(shelfProjectScope)
  const openApiSettings = useCallback((target: ApiSettingsTarget | '' = '') => {
    dispatchOpenSettings(target)
  }, [])

  const nextEventToken = useCallback(() => {
    eventTokenRef.current += 1
    return eventTokenRef.current
  }, [])
  const [researchNoteJump, setResearchNoteJump] = useState<{ messageId: number; token: number } | null>(null)

  const captureTimelineScrollTop = useCallback(() => {
    const scrollHost = splitLayoutRef.current?.querySelector<HTMLElement>('.kb-main-scroll')
    timelineScrollRestoreTopRef.current = scrollHost ? scrollHost.scrollTop : null
  }, [splitLayoutRef])

  const handleTimelineBlockedJump = useCallback(() => {
    message.info(S.timeline_jump_blocked)
  }, [S.timeline_jump_blocked])

  const {
    timelineOpen,
    timelineItems,
    timelineJump,
    timelineTrackedMessageIds,
    activeTimelineUserMsgId,
    toggleTimelineOpen,
    resetTimeline,
    openTimeline,
    jumpToTimelineItem,
    handleTimelineJumpHandled,
    handleTrackedMessageActive,
  } = useChatTimeline({
    messages,
    labels: S,
    liveRunning,
    onBlockedJump: handleTimelineBlockedJump,
    nextToken: nextEventToken,
    onBeforeToggle: captureTimelineScrollTop,
  })

  useEffect(() => {
    const params = new URLSearchParams(location.search)
    const messageId = Math.floor(Number(params.get('note_message') || 0))
    const conversationId = String(params.get('conversation') || '').trim()
    if (!messageId || !conversationId || activeConvId !== conversationId) return
    if (messages.some(item => Number(item.id || 0) === messageId)) {
      setResearchNoteJump(current => current?.messageId === messageId
        ? current
        : { messageId, token: nextEventToken() })
      return
    }
    if (messagesHasMoreBefore && !conversationLoading && !messagesLoadingMore) {
      void loadOlderMessages()
      return
    }
    if (!conversationLoading && !messagesLoadingMore && !messagesHasMoreBefore) {
      params.delete('note_message')
      const search = params.toString()
      navigate({ pathname: '/', search: search ? `?${search}` : '' }, { replace: true })
    }
  }, [
    activeConvId,
    conversationLoading,
    loadOlderMessages,
    location.search,
    messages,
    messagesHasMoreBefore,
    messagesLoadingMore,
    navigate,
    nextEventToken,
  ])

  const handleMessageJumpHandled = useCallback((target: { messageId: number; token: number }) => {
    if (researchNoteJump?.messageId === target.messageId) {
      setResearchNoteJump(null)
      const params = new URLSearchParams(location.search)
      params.delete('note_message')
      const search = params.toString()
      navigate({ pathname: '/', search: search ? `?${search}` : '' }, { replace: true })
      return
    }
    handleTimelineJumpHandled(target)
  }, [handleTimelineJumpHandled, location.search, navigate, researchNoteJump])

  const {
    citationShelfOpen,
    citationShelfCount,
    openShelfSignal,
    appendSignal,
    consumeAppendSignal,
    resetReaderWorkspaceTransientState,
    openReader,
    openReaderStandalone,
    handleCitationShelfOpenChange,
    handleCitationShelfStateChange,
    activateDockPanel,
    appendReaderSelection,
    addReaderSelectionToShelf,
    addReaderCitationToShelf,
    openReaderCitationShelf,
  } = useReaderWorkspaceActions({
    labels: S,
    activeConversationId: activeConvId,
    shelfProjectId,
    desktopReaderEligible,
    readerPayloadRef,
    activeReaderSessionHighlightsRef,
    nextEventToken,
    nextReaderLocateRequestId,
    registerReaderLocateRequest,
    openReaderDock,
    showDockPanel,
    openTimeline,
  })

  useEffect(() => {
    if (!projectStatusId || activeProjectId === projectStatusId) return
    selectProject(projectStatusId)
  }, [activeProjectId, projectStatusId, selectProject])

  const closeProjectStatus = useCallback(() => {
    const params = new URLSearchParams(location.search)
    params.delete('project_status')
    const search = params.toString()
    navigate({ pathname: location.pathname, search: search ? `?${search}` : '' }, { replace: true })
  }, [location.pathname, location.search, navigate])

  const beginProjectJourney = useCallback((projectId: string) => {
    const params = new URLSearchParams(location.search)
    params.delete('project_status')
    params.set('project_journey', projectId)
    navigate({ pathname: location.pathname, search: `?${params.toString()}` }, { replace: true })
  }, [location.pathname, location.search, navigate])

  const continueProjectJourney = useCallback(() => {
    if (!projectJourneyId) return
    const params = new URLSearchParams(location.search)
    params.set('project_journey', projectJourneyId)
    params.set('project_status', projectJourneyId)
    navigate({ pathname: location.pathname, search: `?${params.toString()}` }, { replace: true })
  }, [location.pathname, location.search, navigate, projectJourneyId])

  const endProjectJourney = useCallback(() => {
    const params = new URLSearchParams(location.search)
    params.delete('project_journey')
    params.delete('project_status')
    const search = params.toString()
    navigate({ pathname: location.pathname, search: search ? `?${search}` : '' }, { replace: true })
  }, [location.pathname, location.search, navigate])

  const loadProjectShelfItems = useCallback(async (projectId: string): Promise<CiteShelfItem[]> => {
    const shelf = await chatApi.getCitationShelf({ projectId, scope: 'project' })
    return restoreShelfItems(Array.isArray(shelf.items) ? shelf.items : [])
  }, [])

  const launchProjectMatrix = useCallback(async (
    projectId: string,
    matrixId = '',
    tab: 'matrix' | 'comparisons' = 'matrix',
  ) => {
    const seedItems = await loadProjectShelfItems(projectId)
    setProjectGapId('')
    setProjectBriefLaunch(null)
    setProjectMatrixLaunch({ projectId, matrixId, tab, seedItems })
  }, [loadProjectShelfItems])

  const launchProjectBrief = useCallback(async (
    projectId: string,
    matrixId = '',
    briefId = '',
  ) => {
    const seedItems = await loadProjectShelfItems(projectId)
    setProjectGapId('')
    setProjectMatrixLaunch(null)
    setProjectBriefLaunch({ projectId, matrixId, briefId, seedItems })
  }, [loadProjectShelfItems])

  const openProjectEvidence = useCallback((evidence: Record<string, unknown>) => {
    const sourcePath = String(evidence.source_path || evidence.sourcePath || '').trim()
    if (!sourcePath) {
      message.info(S.reader_missing_path)
      return
    }
    openReader({
      sourcePath,
      sourceName: String(evidence.source_name || evidence.sourceName || evidence.title || ''),
      headingPath: String(evidence.heading_path || evidence.headingPath || evidence.location_label || ''),
      snippet: String(evidence.evidence_quote || evidence.shelfExcerpt || ''),
      highlightSnippet: String(evidence.evidence_quote || evidence.shelfExcerpt || ''),
      blockId: String(evidence.block_id || evidence.blockId || '') || undefined,
      anchorId: String(evidence.anchor_id || evidence.anchorId || '') || undefined,
      strictLocate: true,
    })
  }, [S.reader_missing_path, openReader])

  const handleProjectStatusAction = useCallback(async (action: ProjectResearchStatusAction) => {
    const projectId = projectStatusId
    if (!projectId) return
    beginProjectJourney(projectId)
    if (action.target === 'evidence_matrix') {
      if (!EVIDENCE_MATRIX_WORKSPACE_ENABLED) return
      await launchProjectMatrix(
        projectId,
        action.matrix_id,
        action.workspace_tab === 'comparisons' ? 'comparisons' : 'matrix',
      )
      return
    }
    if (action.target === 'research_gaps') {
      setProjectMatrixLaunch(null)
      setProjectBriefLaunch(null)
      setProjectGapId(projectId)
      return
    }
    if (action.target === 'research_brief') {
      await launchProjectBrief(projectId, action.matrix_id, action.brief_id)
      return
    }
    if (action.target === 'citation_shelf') {
      selectProject(projectId)
      const activeProject = String(activeConversation?.project_id || '')
      if (!activeConvId || activeProject !== projectId) {
        await createConversation()
      }
      window.setTimeout(openReaderCitationShelf, 0)
    }
  }, [
    activeConvId,
    activeConversation?.project_id,
    beginProjectJourney,
    createConversation,
    launchProjectBrief,
    launchProjectMatrix,
    openReaderCitationShelf,
    projectStatusId,
    selectProject,
  ])

  const handleResearchContextFollowUp = useCallback((pack: SelectedResearchContextPack, promptText: string) => {
    handleResearchContextPackChange(pack)
    appendReaderSelection(promptText)
  }, [appendReaderSelection, handleResearchContextPackChange])

  useEffect(() => {
    const projectChanged = previousShelfProjectScopeRef.current !== shelfProjectScope
    previousShelfProjectScopeRef.current = shelfProjectScope
    resetTimeline()
    resetReaderDock()
    resetReaderLocateRepair()
    if (projectChanged) {
      setRightDockPanel('timeline')
    } else {
      setRightDockPanel((current) => (current === 'reader' ? 'timeline' : current))
    }
    resetReaderWorkspaceTransientState(projectChanged)
  }, [
    activeConvId,
    resetReaderDock,
    resetReaderLocateRepair,
    resetReaderWorkspaceTransientState,
    resetTimeline,
    setRightDockPanel,
    shelfProjectScope,
  ])

  useEffect(() => {
    const convId = String(activeConvId || '').trim()
    if (!convId || queryScopeConversationRef.current === convId) return
    const activeConversationId = String(activeConversation?.id || '').trim()
    const hasLoadedConversation = activeConversationId === convId
    const hasGuideBinding = Boolean(activeGuideBinding?.sourcePath)
    if (!hasLoadedConversation && !hasGuideBinding) return
    queryScopeConversationRef.current = convId
    const isPaperGuide = Boolean(
      (hasLoadedConversation && activeConversation?.mode === 'paper_guide')
      || hasGuideBinding,
    )
    setQueryScope(isPaperGuide ? 'current_paper' : 'library')
  }, [activeConvId, activeConversation?.id, activeConversation?.mode, activeGuideBinding?.sourcePath])

  useEffect(() => {
    const hasCurrentPaper = Boolean(researchContext.activeSource.ready)
    const hasBasket = Boolean(currentSelectedResearchContext?.items?.length)
    setQueryScope((current) => {
      if (current === 'library') return current
      return resolveQueryScope(current, { hasCurrentPaper, hasBasket })
    })
  }, [researchContext.activeSource.ready, currentSelectedResearchContext])

  useLayoutEffect(() => {
    const targetTop = timelineScrollRestoreTopRef.current
    if (targetTop == null) return
    timelineScrollRestoreTopRef.current = null
    const scrollHost = splitLayoutRef.current?.querySelector<HTMLElement>('.kb-main-scroll')
    if (!scrollHost) return
    let cancelled = false
    const restore = () => {
      if (cancelled) return
      scrollHost.scrollTop = targetTop
    }
    const frameA = window.requestAnimationFrame(restore)
    const frameB = window.requestAnimationFrame(() => {
      window.requestAnimationFrame(restore)
    })
    return () => {
      cancelled = true
      window.cancelAnimationFrame(frameA)
      window.cancelAnimationFrame(frameB)
    }
  }, [desktopReaderEligible, readerOpen, rightDockCollapsed, splitLayoutRef, timelineOpen])

  const {
    onUpload,
    onRetryUpload,
    onCancelUpload,
    onDismissUploadItem,
    onStartGuideFromUpload,
  } = useChatUploadFlow(S)

  const resolvedQueryScope = resolveQueryScope(queryScope, {
    hasCurrentPaper: Boolean(researchContext.activeSource.ready),
    hasBasket: Boolean(currentSelectedResearchContext?.items?.length),
  })
  const localSemanticScopeEligible = resolvedQueryScope !== 'library'
  const effectiveRetrievalMode = (
    localSemanticScopeEligible
    && localSemanticRetrieval.preferredMode === 'hybrid_local'
    && localSemanticRetrieval.status?.hybrid_local?.state === 'ready'
  ) ? 'hybrid_local' : 'bm25'

  const onSend = useChatSendFlow({
    labels: S,
    researchContext,
    queryScope,
    selectedResearchContext: currentSelectedResearchContext,
    externalSupplementMode,
    retrievalMode: effectiveRetrievalMode,
    reasoningMode,
    onOpenApiSettings: openApiSettings,
    onSelectedResearchContextConsumed: clearSelectedResearchContextIfCurrent,
  })

  const visibleMessages = liveRunning
    ? messages.slice(-Math.min(messages.length, LIVE_WINDOW))
    : messages
  const deferredRefs = useDeferredValue(refs)
  const hiddenCount = liveRunning
    ? Math.max(0, messages.length - visibleMessages.length)
    : 0
  const effectiveGuide = useMemo(() => {
    const sourcePath = researchContext.guideSource.sourcePath
    const sourceName = researchContext.guideSource.sourceName
    return { sourcePath, sourceName }
  }, [researchContext.guideSource.sourceName, researchContext.guideSource.sourcePath])

  const [localEvidenceSearching, setLocalEvidenceSearching] = useState(false)
  const onSendLocalEvidenceOnly = useCallback(async (rawText: string): Promise<boolean> => {
    const cleanPrompt = String(rawText || '').trim()
    if (!cleanPrompt) return false
    setLocalEvidenceSearching(true)
    try {
      let convId = String(activeConvId || '').trim()
      if (!convId) {
        if (effectiveGuide.sourcePath) {
          convId = await createPaperGuideConversation({
            sourcePath: effectiveGuide.sourcePath,
            sourceName: effectiveGuide.sourceName,
            sourceReady: Boolean(researchContext.guideSource.ready),
          })
        } else {
          convId = await createConversation()
        }
      }
      const contextPackForSend = resolvedQueryScope === 'basket' ? currentSelectedResearchContext : null
      const sourceLockPath = resolvedQueryScope === 'current_paper'
        ? String(researchContext.activeSource.sourcePath || '').trim()
        : ''
      const sourceLockName = resolvedQueryScope === 'current_paper'
        ? String(researchContext.activeSource.sourceName || '').trim()
        : ''
      await runLocalEvidenceTurn(convId, {
        prompt: cleanPrompt,
        top_k: settings.topK || 6,
        query_scope: resolvedQueryScope,
        prompt_context: contextPackForSend
          ? (contextPackForSend as unknown as Record<string, unknown>)
          : null,
        source_lock_path: sourceLockPath,
        source_lock_name: sourceLockName,
      })
      if (contextPackForSend) {
        clearSelectedResearchContextIfCurrent(contextPackForSend.id)
      }
      await Promise.all([
        refreshActiveConversationLocale(),
        loadSidebarData().catch(() => {}),
      ])
      return true
    } catch (err: unknown) {
      const detail = err instanceof Error ? err.message : String(err || '')
      message.error(detail || S.upload_failed_generic)
      return false
    } finally {
      setLocalEvidenceSearching(false)
    }
  }, [
    S.upload_failed_generic,
    activeConvId,
    clearSelectedResearchContextIfCurrent,
    createConversation,
    createPaperGuideConversation,
    currentSelectedResearchContext,
    effectiveGuide.sourceName,
    effectiveGuide.sourcePath,
    loadSidebarData,
    refreshActiveConversationLocale,
    researchContext.activeSource.sourceName,
    researchContext.activeSource.sourcePath,
    researchContext.guideSource.ready,
    resolvedQueryScope,
    settings.topK,
  ])

  const handleShelfActivityChange = useCallback((state: ShelfActivityState) => {
    setShelfActivity((current) => (
      current.summary === state.summary
        && current.repair === state.repair
        && current.autoRepair === state.autoRepair
        && current.background === state.background
        && current.count === state.count
        ? current
        : state
    ))
  }, [])
  const handleResearchNotesStateChange = useCallback((state: { count: number }) => {
    setResearchNotesCount(Math.max(0, Math.floor(Number(state.count || 0))))
  }, [])

  const {
    dockTimelineAvailable,
    dockReaderAvailable,
    showRightDock,
    activeRightDockPanel,
    desktopReaderVisible,
    rightDockExpanded,
    showDesktopTimeline,
    showInlineTimelineToggle,
    showConversationMeta,
    hideConversationMetaOnDesktop,
    guideSourceLabel,
    guideSourceReady,
    guideStatusLabel,
  } = useChatWorkspaceChrome({
    labels: S,
    researchContext,
    conversationLoading,
    timelineItemCount: timelineItems.length,
    citationShelfOpen,
    citationShelfCount,
    researchNotesCount,
    readerOpen,
    desktopReaderEligible,
    rightDockPanel,
    rightDockCollapsed,
  })
  const chatComposer = (
    <>
      {EVIDENCE_MATRIX_WORKSPACE_ENABLED && projectJourneyId && !projectStatusId ? (
        <div className="kb-project-journey-resume" data-testid="project-journey-resume">
          <div className="kb-project-journey-resume-copy">
            <span>{S.project_journey_active}</span>
            <strong>{projectJourneyName || S.project_status_project_fallback}</strong>
          </div>
          <div className="kb-project-journey-resume-actions">
            <Button size="small" type="primary" onClick={continueProjectJourney}>
              {S.project_journey_continue}
            </Button>
            <Button size="small" type="text" onClick={endProjectJourney}>
              {S.project_journey_end}
            </Button>
          </div>
        </div>
      ) : null}
      {currentSelectedResearchContext ? (
        <div className="kb-chat-context-pack-wrap" data-testid="chat-context-pack">
          <div className="kb-chat-context-pack">
            <div className="kb-chat-context-pack-main">
              <span className="kb-chat-context-pack-label">
                {S.research_context_pack_label || 'Next answer context'}
              </span>
              <span className="kb-chat-context-pack-text">
                {(S.research_context_pack_summary || '{n} excerpts · ~{tokens} tokens')
                  .replace('{n}', String(currentSelectedResearchContext.items.length))
                  .replace('{tokens}', String(currentSelectedResearchContext.tokenEstimate))}
              </span>
            </div>
            <button
              type="button"
              className="kb-chat-context-pack-clear"
              onClick={clearSelectedResearchContext}
              data-testid="chat-context-pack-clear"
            >
              {S.research_context_pack_clear || 'Clear'}
            </button>
          </div>
        </div>
      ) : null}
      <ChatInput
        onSend={onSend}
        onStop={cancelGen}
        onUpload={onUpload}
        onRetryUploadItem={onRetryUpload}
        onCancelUploadItem={onCancelUpload}
        onRemoveImage={removePendingImage}
        onDismissUploadItem={onDismissUploadItem}
        onStartGuideFromUpload={onStartGuideFromUpload}
        uploadItems={uploadItems}
        pendingImages={pendingImages}
        uploading={uploading}
        generating={!!generation}
        appendSignal={appendSignal}
        onAppendSignalConsumed={consumeAppendSignal}
        queryScope={resolvedQueryScope}
        queryScopeOptions={[
          { value: 'current_paper', disabled: !researchContext.activeSource.ready },
          { value: 'basket', disabled: !currentSelectedResearchContext?.items?.length },
          { value: 'library' },
        ]}
        onQueryScopeChange={setQueryScope}
        localSemanticStatus={localSemanticRetrieval.status}
        localRetrievalMode={localSemanticRetrieval.preferredMode}
        localSemanticScopeEligible={localSemanticScopeEligible}
        localSemanticBusy={localSemanticRetrieval.busy}
        onLocalRetrievalModeChange={localSemanticRetrieval.setPreferredMode}
        onLocalSemanticInspect={localSemanticRetrieval.refresh}
        onLocalSemanticEnable={localSemanticRetrieval.enable}
        onLocalSemanticResume={localSemanticRetrieval.resume}
        onLocalSemanticCancel={localSemanticRetrieval.cancel}
        onLocalSemanticRemove={localSemanticRetrieval.remove}
        externalSupplementMode={externalSupplementMode}
        onExternalSupplementModeChange={setExternalSupplementMode}
        reasoningMode={reasoningMode}
        onReasoningModeChange={setReasoningMode}
        webSupplementAvailable={settings.webSearchAvailable}
        onConfigureWebSupplement={() => openApiSettings('web')}
        showLocalEvidenceOnly={settings.loaded && (!settings.hasTextApiKey || researchContext.api.text.blocked)}
        localEvidenceSearching={localEvidenceSearching}
        onSendLocalEvidenceOnly={onSendLocalEvidenceOnly}
      />
    </>
  )
  const apiConnectionAlertTarget = researchContext.api.connectionAlertTarget
  const connectionAlert = apiConnectionAlertTarget === 'text' && !settings.hasTextApiKey ? null : (
    <ChatConnectionAlert
      labels={S}
      researchContext={researchContext}
      onOpenSettings={openApiSettings}
    />
  )
  const chatActivityItems = useChatActivityItems({
    labels: S,
    refs: deferredRefs,
    conversationLoading,
    messagesLoadingMore,
    liveRunning,
    uploading,
    shelfActivity,
    researchContext,
    apiConnectionAlertTarget,
  })
  const chatActivityStrip = (
    <ChatActivityStrip
      items={chatActivityItems}
      debugEnabled={debugPanelEnabled}
      debugSnapshot={debugSnapshot}
      labels={S}
    />
  )
  const researchContextAttrs = useResearchContextAttrs(researchContext)

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div data-testid="research-context-state" hidden {...researchContextAttrs} />
      {!activeConvId && messages.length === 0 ? (
        <>
          {connectionAlert}
          {chatActivityStrip}
          <div className="kb-empty-state flex flex-1 flex-col items-center justify-center gap-4 px-4">
            <div className="kb-empty-brand">
              <div className="kb-empty-logo-wrap flex h-14 w-14 items-center justify-center overflow-hidden rounded-full">
                <img src="/pi_logo.png" alt="Pi_zaya logo" className="kb-empty-logo h-9 w-9 object-contain" loading="lazy" />
              </div>
              <div className="kb-empty-copy">
                <div className="kb-empty-product">{S.brand_name}</div>
                <div className="kb-empty-typewriter" aria-label={S.brand_home_title}>
                  {S.brand_home_title}
                </div>
              </div>
            </div>
            {onboardingStatus?.current_step === 'ask_question' ? (
              <section className="kb-first-run-questions" data-testid="first-run-questions">
                <div className="kb-first-run-questions-copy">
                  <strong>{S.first_run_questions_title}</strong>
                  <span>{S.first_run_questions_desc}</span>
                </div>
                <div className="kb-first-run-question-list">
                  {firstRunQuestions.map((question) => (
                    <button
                      key={question}
                      type="button"
                      onClick={() => {
                        setQueryScope('library')
                        appendReaderSelection(question)
                      }}
                    >
                      {question}
                    </button>
                  ))}
                </div>
              </section>
            ) : null}
          </div>
          {chatComposer}
        </>
      ) : (
        <>
          {connectionAlert}
          {!liveRunning && <ModelRecovery messages={messages} onLocal={onSendLocalEvidenceOnly}
            onFast={() => setReasoningMode('fast')} fast={reasoningMode === 'fast'}
            busy={localEvidenceSearching} onSettings={() => openApiSettings('text')} />}
          {chatActivityStrip}

          {!liveRunning && messagesHasMoreBefore ? (
            <div className="border-b border-[var(--border)] bg-[var(--panel)]/60 px-4 py-3">
              <div className="mx-auto flex max-w-5xl items-center gap-3">
                <Button size="small" loading={messagesLoadingMore} onClick={() => { void loadOlderMessages() }}>
                  {S.show_older.replace('{n}', String(HISTORY_PAGE_SIZE))}
                </Button>
                <Text type="secondary" className="text-xs">
                  {S.show_older_paged}
                </Text>
              </div>
            </div>
          ) : null}

          {conversationLoading ? (
            <div className="border-b border-[var(--border)] bg-[var(--panel)]/40 px-4 py-2">
              <div className="mx-auto max-w-5xl">
                <Text type="secondary" className="text-xs">
                  {S.loading_conversation}
                </Text>
              </div>
            </div>
          ) : null}

          {liveRunning && hiddenCount > 0 ? (
            <div className="border-b border-[var(--border)] bg-[var(--panel)]/40 px-4 py-2">
              <div className="mx-auto max-w-5xl">
                <Text type="secondary" className="text-xs">
                  {S.live_stream_hint.replace('{n}', String(visibleMessages.length))}
                </Text>
              </div>
            </div>
          ) : null}

          {showConversationMeta ? (
            <div className={`px-4 pb-2 pt-3 ${hideConversationMetaOnDesktop ? 'lg:hidden' : ''}`}>
              <div className="mx-auto max-w-7xl">
                <section className="kb-chat-meta-shell">
                  <div
                    className="kb-chat-meta-strip"
                    data-testid="research-context-strip"
                    {...researchContextAttrs}
                  >
                    {timelineItems.length > 0 ? (
                      <div className="kb-chat-meta-inline-block">
                        <span className="kb-chat-meta-label">{S.timeline_label}</span>
                        <span className="kb-chat-meta-badge">{S.timeline_badge.replace('{n}', String(timelineItems.length))}</span>
                        {showInlineTimelineToggle ? (
                          <Button
                            size="small"
                            type="text"
                            className="kb-chat-meta-action"
                            onClick={toggleTimelineOpen}
                          >
                          {timelineOpen ? S.timeline_collapse : S.timeline_expand}
                          </Button>
                        ) : null}
                      </div>
                    ) : null}
                    {researchContext.mode === 'paper_guide' ? (
                      <div className="kb-chat-meta-inline-block kb-chat-meta-inline-guide">
                        <span className="kb-chat-meta-label">{S.timeline_guide_label}</span>
                        <span className="kb-chat-meta-source" title={guideSourceLabel}>{guideSourceLabel}</span>
                        <span className={`kb-chat-meta-state ${guideSourceReady ? 'is-ready' : 'is-pending'}`}>
                          {guideStatusLabel}
                        </span>
                      </div>
                    ) : null}
                  </div>
                  {timelineOpen && timelineItems.length > 0 ? (
                    <div className="kb-chat-meta-mobile-rail lg:hidden">
                      <div className="flex gap-2 overflow-x-auto">
                        {timelineItems.map((item) => (
                          <button
                            key={`m-timeline-mobile-${item.userMsgId}-${item.order}`}
                            type="button"
                            className={`kb-chat-meta-rail-pill ${activeTimelineUserMsgId === item.userMsgId ? 'is-active' : ''}`}
                            onClick={() => jumpToTimelineItem(item)}
                          >
                            Q{item.order}
                          </button>
                        ))}
                      </div>
                    </div>
                  ) : null}
                </section>
              </div>
            </div>
          ) : null}

          <div
            ref={splitLayoutRef}
            className={`kb-chat-main-region relative flex min-h-0 flex-1 ${
              showDesktopTimeline ? 'has-timeline-rail' : ''
            }`}
          >
            <div className={`kb-chat-workspace flex min-h-0 min-w-0 flex-1 flex-col ${
              citationShelfOpen ? 'is-citation-shelf-open' : ''
            }`}>
              <div className="flex min-h-0 min-w-0 flex-1 flex-col">
                {conversationLoading ? (
                  <div className="flex min-h-0 flex-1 flex-col gap-4 overflow-hidden px-6 py-6">
                    <div className="h-5 w-40 animate-pulse rounded-full bg-black/[0.06] dark:bg-white/[0.08]" />
                    <div className="ml-auto h-24 w-[68%] animate-pulse rounded-lg bg-black/[0.05] dark:bg-white/[0.06]" />
                    <div className="h-32 w-[82%] animate-pulse rounded-lg bg-black/[0.04] dark:bg-white/[0.05]" />
                    <div className="ml-auto h-20 w-[58%] animate-pulse rounded-lg bg-black/[0.05] dark:bg-white/[0.06]" />
                  </div>
                ) : (
                  <MessageList
                    activeConvId={activeConvId}
                    shelfProjectId={shelfProjectId}
                    messages={visibleMessages}
                    refs={deferredRefs}
                    generationPartial={generation?.partial}
                    generationStage={generation?.stage}
                    generationTrace={generation?.researchTrace}
                    generationAgentTrace={generation?.agentTrace}
                    generationAgentSourceSummary={generation?.agentSourceSummary}
                    generationAnswerContract={generation?.answerContract}
                    jumpTarget={researchNoteJump || timelineJump}
                    onJumpHandled={handleMessageJumpHandled}
                    trackedMessageIds={timelineTrackedMessageIds}
                    onTrackedMessageActive={handleTrackedMessageActive}
                    onOpenReader={openReader}
                    readerLocateResults={readerLocateResults}
                    onShelfOpenChange={handleCitationShelfOpenChange}
                    onShelfStateChange={handleCitationShelfStateChange}
                    onShelfActivityChange={handleShelfActivityChange}
                    openShelfSignal={openShelfSignal}
                    shelfDockMode={showRightDock}
                    shelfPortalTarget={shelfDockTarget}
                    shelfVisible={activeRightDockPanel === 'shelf'}
                    researchNotesPortalTarget={researchNotesDockTarget}
                    researchNotesVisible={activeRightDockPanel === 'notes'}
                    onResearchNotesStateChange={handleResearchNotesStateChange}
                    sourceQualityRefreshToken={sourceQualityRefreshToken}
                    paperGuideSourcePath={effectiveGuide.sourcePath}
                    paperGuideSourceName={effectiveGuide.sourceName}
                    selectedResearchContextKeys={selectedResearchContextKeys}
                    onResearchContextPackChange={handleResearchContextPackChange}
                    onResearchContextFollowUp={handleResearchContextFollowUp}
                    onRetryMessage={onSend}
                  />
                )}
              </div>
              {chatComposer}
            </div>
            <ReaderWorkspaceDock
              labels={S}
              rightDockExpanded={rightDockExpanded}
              rightDockResizeGuideRef={rightDockResizeGuideRef}
              rightDockResizing={rightDockResizing}
              onBeginResize={beginRightDockResize}
              onResizeMove={handleRightDockResizeMove}
              onCommitResize={commitRightDockResize}
              onCancelResize={cancelRightDockResize}
              showRightDock={showRightDock}
              activeRightDockPanel={activeRightDockPanel}
              rightDockCollapsed={rightDockCollapsed}
              rightDockStyle={rightDockStyle}
              onToggleRightDockCollapsed={toggleRightDockCollapsed}
              onActivateDockPanel={activateDockPanel}
              citationShelfCount={citationShelfCount}
              researchNotesCount={researchNotesCount}
              dockReaderAvailable={dockReaderAvailable}
              dockTimelineAvailable={dockTimelineAvailable}
              timelineItems={timelineItems}
              activeTimelineUserMsgId={activeTimelineUserMsgId}
              onTimelineItemClick={jumpToTimelineItem}
              setShelfDockTarget={setShelfDockTarget}
              setResearchNotesDockTarget={setResearchNotesDockTarget}
              readerOpen={readerOpen}
              readerPayload={readerPayload}
              onCloseReader={closeReader}
              onAppendSelection={appendReaderSelection}
              onCollapseReader={collapseRightDock}
              onOpenReaderStandalone={openReaderStandalone}
              conversationId={activeConvId || ''}
              projectId={shelfProjectId}
              sessionHighlights={activeReaderSessionHighlights}
              onAddSessionHighlight={addReaderSessionHighlight}
              onUpdateSessionHighlight={updateReaderSessionHighlight}
              onRemoveSessionHighlight={removeReaderSessionHighlight}
              onLocateResult={handleReaderLocateResult}
              onAddSelectionToShelf={addReaderSelectionToShelf}
              onAddCitationToShelf={addReaderCitationToShelf}
              onOpenCitationShelf={openReaderCitationShelf}
            />
          </div>
        </>
      )}
      {!desktopReaderVisible && readerOpen ? (
        <Suspense fallback={null}>
          <PaperGuideReaderDrawer
            open={readerOpen}
            payload={readerPayload}
            onClose={closeReader}
            onAppendSelection={appendReaderSelection}
            onOpenStandalone={() => { void openReaderStandalone(readerPayload) }}
            conversationId={activeConvId || ''}
            projectId={shelfProjectId}
            sessionHighlights={activeReaderSessionHighlights}
            onAddSessionHighlight={addReaderSessionHighlight}
            onUpdateSessionHighlight={updateReaderSessionHighlight}
            onRemoveSessionHighlight={removeReaderSessionHighlight}
            onLocateResult={handleReaderLocateResult}
            onAddSelectionToShelf={addReaderSelectionToShelf}
            onAddCitationToShelf={addReaderCitationToShelf}
            onOpenCitationShelf={openReaderCitationShelf}
          />
        </Suspense>
      ) : null}
      {EVIDENCE_MATRIX_WORKSPACE_ENABLED && Boolean(projectStatusId) ? (
        <Suspense fallback={null}>
          <ProjectActionCenter
            open={Boolean(projectStatusId)}
            projectId={projectStatusId}
            projectName={projectStatusName}
            onClose={closeProjectStatus}
            onAction={handleProjectStatusAction}
            hiddenActionTargets={HIDDEN_PROJECT_ACTION_TARGETS}
          />
        </Suspense>
      ) : null}
      {EVIDENCE_MATRIX_WORKSPACE_ENABLED && Boolean(projectGapId) ? (
        <Suspense fallback={null}>
          <ResearchGapWorkspace
            open={Boolean(projectGapId)}
            projectId={projectGapId}
            onClose={() => setProjectGapId('')}
            onOpenEvidence={openProjectEvidence}
            onOpenBrief={(briefId, matrixId) => {
              const projectId = projectGapId
              void launchProjectBrief(projectId, matrixId, briefId)
            }}
            onOpenMatrix={EVIDENCE_MATRIX_WORKSPACE_ENABLED ? (matrixId) => {
              const projectId = projectGapId
              void launchProjectMatrix(projectId, matrixId)
            } : undefined}
          />
        </Suspense>
      ) : null}
      {EVIDENCE_MATRIX_WORKSPACE_ENABLED && Boolean(projectMatrixLaunch) ? (
        <Suspense fallback={null}>
          <EvidenceMatrixWorkspace
            open={Boolean(projectMatrixLaunch)}
            projectId={projectMatrixLaunch?.projectId || ''}
            activeConvId={activeConvId}
            seedItems={projectMatrixLaunch?.seedItems || []}
            initialMatrixId={projectMatrixLaunch?.matrixId || ''}
            initialTab={projectMatrixLaunch?.tab || 'matrix'}
            onClose={() => setProjectMatrixLaunch(null)}
            onOpenEvidence={openProjectEvidence}
            onUseForBrief={(matrix) => {
              const projectId = projectMatrixLaunch?.projectId || ''
              void launchProjectBrief(projectId, matrix.id)
            }}
            onOpenBrief={(briefId, matrixId) => {
              const projectId = projectMatrixLaunch?.projectId || ''
              void launchProjectBrief(projectId, matrixId, briefId)
            }}
          />
        </Suspense>
      ) : null}
      {EVIDENCE_MATRIX_WORKSPACE_ENABLED && Boolean(projectBriefLaunch) ? (
        <Suspense fallback={null}>
          <ResearchBriefWorkspace
            open={Boolean(projectBriefLaunch)}
            projectId={projectBriefLaunch?.projectId || ''}
            activeConvId={activeConvId}
            seedItems={projectBriefLaunch?.seedItems || []}
            sourceMatrixId={projectBriefLaunch?.matrixId || ''}
            initialBriefId={projectBriefLaunch?.briefId || ''}
            onClose={() => setProjectBriefLaunch(null)}
            onOpenEvidence={openProjectEvidence}
          />
        </Suspense>
      ) : null}
    </div>
  )
}
