import type { MouseEvent } from 'react'
import type { Message } from '../../api/chat'
import { dedupeEvidenceDrawerDetails, type AnswerSourceNoticeViewModel } from './answerSourceNoticeViewModel'
import { AssistantMessageNotices } from './AssistantMessageNotices'
import type { CiteDetail } from './citationState'
import { LocalEquationLocations } from './LocalEquationLocations'
import { LocalEvidenceReview } from './LocalEvidenceReview'
import { MarkdownRenderer } from './MarkdownRenderer'
import type { ReaderOpenPayload } from './reader/readerTypes'
import type { MessageMarkdownLocateProps } from './messageMarkdownLocateProps'
import type { LowConfidenceMetaLite } from './messageLowConfidence'

interface AssistantCompletedMessageContentProps {
  bodyContent: string
  citeDetails: CiteDetail[]
  linkifyPlainCitations: boolean
  lowConfidenceMeta: LowConfidenceMetaLite | null
  markdownLocateProps: MessageMarkdownLocateProps
  message: Message
  onCitationClick: (detail: CiteDetail, event: MouseEvent<HTMLElement>) => void
  onCitationHover: (detail: CiteDetail, event: MouseEvent<HTMLElement>) => void
  onCitationLeave: () => void
  onOpenReader?: (target: ReaderOpenPayload) => void
  onOpenEvidence: (sourceNotice: AnswerSourceNoticeViewModel) => void
  provenanceModeLabel: string
  S: Record<string, string>
}

export function AssistantCompletedMessageContent({
  bodyContent,
  citeDetails,
  linkifyPlainCitations,
  lowConfidenceMeta,
  markdownLocateProps,
  message,
  onCitationClick,
  onCitationHover,
  onCitationLeave,
  onOpenReader,
  onOpenEvidence,
  provenanceModeLabel,
  S,
}: AssistantCompletedMessageContentProps) {
  return (
    <>
      <AssistantMessageNotices
        message={message}
        localEvidenceCount={dedupeEvidenceDrawerDetails(citeDetails).filter((detail) => !detail.isInpaper && detail.sourcePath).length}
        lowConfidenceMeta={lowConfidenceMeta}
        provenanceModeLabel={provenanceModeLabel}
        onOpenEvidence={onOpenEvidence}
        S={S}
      />
      <MarkdownRenderer
        content={bodyContent}
        citeDetails={citeDetails}
        linkifyPlainCitations={linkifyPlainCitations}
        onCitationClick={onCitationClick}
        onCitationHover={onCitationHover}
        onCitationLeave={onCitationLeave}
        {...markdownLocateProps}
      />
      <LocalEquationLocations message={message} bodyContent={bodyContent} open={onOpenReader} S={S} />
      {message.meta?.local_evidence_only === true && (
        <LocalEvidenceReview
          message={message}
          bodyContent={bodyContent}
          citeDetails={citeDetails}
          onCitationClick={onCitationClick}
          onOpenReader={onOpenReader}
          S={S}
        />
      )}
    </>
  )
}
