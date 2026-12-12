import { Suspense, lazy } from 'react'
import type { CitationShelfRecord, Message, ResearchNoteRecord } from '../../api/chat'
import { EVIDENCE_MATRIX_WORKSPACE_ENABLED } from '../../utils/featureFlags'
import type { AnswerSourceNoticeViewModel } from './answerSourceNoticeViewModel'
import { CitationPopover } from './CitationPopover'
import type { CiteDetail, CiteShelfItem } from './citationState'
import { EvidenceDrawer } from './EvidenceDrawer'

const EvidenceMatrixWorkspace = lazy(() => import('./EvidenceMatrixWorkspace').then((m) => ({ default: m.EvidenceMatrixWorkspace })))
const ResearchBriefWorkspace = lazy(() => import('./ResearchBriefWorkspace').then((m) => ({ default: m.ResearchBriefWorkspace })))
const ResearchGapWorkspace = lazy(() => import('./ResearchGapWorkspace').then((m) => ({ default: m.ResearchGapWorkspace })))
const ResearchNoteModal = lazy(() => import('./ResearchNoteModal').then((m) => ({ default: m.ResearchNoteModal })))

interface MessageListOverlaysProps {
  S: Record<string, string>
  activeConvId?: string | null
  shelfProjectId?: string | null
  messages: Message[]
  shelfItems: CiteShelfItem[]
  researchNotes: ResearchNoteRecord[]
  popoverDetail: CiteDetail | null
  popoverPos: { x: number; y: number } | null
  popoverPinned: boolean
  popoverLoading: boolean
  popoverGuideLoading: boolean
  popoverInShelf: boolean
  onCloseCitationPopover: () => void
  onAddToShelf: (detail: CiteDetail) => void
  onOpenCitationShelfFromPopover: () => void
  onOpenReaderFromDetail: (detail: CiteDetail) => void
  onStartPaperGuideFromDetail: (detail: CiteDetail) => void
  onKeepCitationPreviewOpen: () => void
  onScheduleCitationPreviewClose: () => void
  evidenceDrawerSource: AnswerSourceNoticeViewModel | null
  evidenceDrawerCiteDetails: CiteDetail[]
  onCloseEvidenceDrawer: () => void
  hasReaderHandler: boolean
  openResearchBriefEvidence: (evidence: Record<string, unknown>) => void
  researchBriefOpen: boolean
  researchBriefSeedItems: CiteShelfItem[]
  researchBriefSourceMatrixId: string
  researchBriefInitialId: string
  onCloseResearchBrief: () => void
  onOpenBriefFromWorkspace: (briefId: string, matrixId: string, seedItems: CiteShelfItem[]) => void
  researchGapOpen: boolean
  onCloseResearchGap: () => void
  onApplyResearchGapShelf: (record: CitationShelfRecord) => void
  onOpenMatrixFromGap: (matrixId: string) => void
  evidenceMatrixOpen: boolean
  evidenceMatrixSeedItems: CiteShelfItem[]
  evidenceMatrixInitialId: string
  onCloseEvidenceMatrix: () => void
  onUseMatrixForBrief: (matrixId: string) => void
  renderedShelfNode: React.ReactNode
  renderedResearchNotesNode: React.ReactNode
  researchNoteOpen: boolean
  researchNoteInitialMessageId: number | null
  researchNoteInitialNoteId: string
  onUpsertResearchNote: (note: ResearchNoteRecord) => void
  onCloseResearchNote: () => void
}

export function MessageListOverlays({
  S,
  activeConvId,
  shelfProjectId,
  messages,
  shelfItems,
  researchNotes,
  popoverDetail,
  popoverPos,
  popoverPinned,
  popoverLoading,
  popoverGuideLoading,
  popoverInShelf,
  onCloseCitationPopover,
  onAddToShelf,
  onOpenCitationShelfFromPopover,
  onOpenReaderFromDetail,
  onStartPaperGuideFromDetail,
  onKeepCitationPreviewOpen,
  onScheduleCitationPreviewClose,
  evidenceDrawerSource,
  evidenceDrawerCiteDetails,
  onCloseEvidenceDrawer,
  hasReaderHandler,
  openResearchBriefEvidence,
  researchBriefOpen,
  researchBriefSeedItems,
  researchBriefSourceMatrixId,
  researchBriefInitialId,
  onCloseResearchBrief,
  onOpenBriefFromWorkspace,
  researchGapOpen,
  onCloseResearchGap,
  onApplyResearchGapShelf,
  onOpenMatrixFromGap,
  evidenceMatrixOpen,
  evidenceMatrixSeedItems,
  evidenceMatrixInitialId,
  onCloseEvidenceMatrix,
  onUseMatrixForBrief,
  renderedShelfNode,
  renderedResearchNotesNode,
  researchNoteOpen,
  researchNoteInitialMessageId,
  researchNoteInitialNoteId,
  onUpsertResearchNote,
  onCloseResearchNote,
}: MessageListOverlaysProps) {
  return (
    <>
      <CitationPopover
        pinned={popoverPinned}
        detail={popoverDetail}
        position={popoverPos}
        loading={popoverLoading}
        guideLoading={popoverGuideLoading}
        inShelf={popoverInShelf}
        onClose={onCloseCitationPopover}
        onAddToShelf={onAddToShelf}
        onOpenShelf={onOpenCitationShelfFromPopover}
        onOpenReader={onOpenReaderFromDetail}
        onStartGuide={onStartPaperGuideFromDetail}
        onMouseEnter={onKeepCitationPreviewOpen}
        onMouseLeave={onScheduleCitationPreviewClose}
      />
      <EvidenceDrawer
        open={Boolean(evidenceDrawerSource)}
        sourceNotice={evidenceDrawerSource}
        citeDetails={evidenceDrawerCiteDetails}
        onClose={onCloseEvidenceDrawer}
        onOpenReader={hasReaderHandler ? onOpenReaderFromDetail : undefined}
        onAddToShelf={onAddToShelf}
        S={S}
      />
      {EVIDENCE_MATRIX_WORKSPACE_ENABLED && researchBriefOpen ? (
        <Suspense fallback={null}>
          <ResearchBriefWorkspace
            open={researchBriefOpen}
            projectId={String(shelfProjectId || '').trim()}
            activeConvId={activeConvId}
            seedItems={researchBriefSeedItems}
            sourceMatrixId={researchBriefSourceMatrixId}
            initialBriefId={researchBriefInitialId}
            onClose={onCloseResearchBrief}
            onOpenEvidence={hasReaderHandler ? openResearchBriefEvidence : undefined}
          />
        </Suspense>
      ) : null}
      {EVIDENCE_MATRIX_WORKSPACE_ENABLED && researchGapOpen ? (
        <Suspense fallback={null}>
          <ResearchGapWorkspace
            open={researchGapOpen}
            projectId={String(shelfProjectId || '').trim()}
            onClose={onCloseResearchGap}
            onOpenEvidence={hasReaderHandler ? openResearchBriefEvidence : undefined}
            onShelfChanged={onApplyResearchGapShelf}
            onOpenBrief={(briefId, matrixId) => onOpenBriefFromWorkspace(briefId, matrixId, shelfItems)}
            onOpenMatrix={EVIDENCE_MATRIX_WORKSPACE_ENABLED ? onOpenMatrixFromGap : undefined}
          />
        </Suspense>
      ) : null}
      {EVIDENCE_MATRIX_WORKSPACE_ENABLED && evidenceMatrixOpen ? (
        <Suspense fallback={null}>
          <EvidenceMatrixWorkspace
            open={evidenceMatrixOpen}
            projectId={String(shelfProjectId || '').trim()}
            activeConvId={activeConvId}
            seedItems={evidenceMatrixSeedItems}
            initialMatrixId={evidenceMatrixInitialId}
            onClose={onCloseEvidenceMatrix}
            onOpenEvidence={hasReaderHandler ? openResearchBriefEvidence : undefined}
            onUseForBrief={(matrix) => onUseMatrixForBrief(matrix.id)}
            onOpenBrief={(briefId, matrixId) => onOpenBriefFromWorkspace(briefId, matrixId, evidenceMatrixSeedItems)}
          />
        </Suspense>
      ) : null}
      {renderedShelfNode}
      {renderedResearchNotesNode}
      {researchNoteOpen ? (
        <Suspense fallback={null}>
          <ResearchNoteModal
            open={researchNoteOpen}
            initialMessageId={researchNoteInitialMessageId}
            initialNoteId={researchNoteInitialNoteId}
            activeConvId={activeConvId}
            projectId={shelfProjectId}
            messages={messages}
            shelfItems={shelfItems}
            notes={researchNotes}
            onSaved={onUpsertResearchNote}
            onClose={onCloseResearchNote}
          />
        </Suspense>
      ) : null}
    </>
  )
}
