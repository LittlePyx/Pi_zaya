import type { CiteDetail } from './citationState'

export function literalExcerptPage(detail: CiteDetail): number | undefined {
  return detail.evidenceSource === 'local_evidence_excerpt' && hasLiteralEvidence(detail)
    && !detail.blockId && !detail.anchorId
    && Number.isSafeInteger(detail.pageStart) && detail.pageStart > 0 && detail.pageEnd === detail.pageStart
    ? detail.pageStart : undefined
}

export function literalExcerptTarget(detail: CiteDetail) {
  if (detail.routingReason === 'local_evidence_turn' && detail.evidenceSource === 'local_evidence_excerpt'
    && detail.bindingStatus === 'grounded' && hasLiteralEvidence(detail) && !detail.blockId && !detail.anchorId
    && Number.isSafeInteger(detail.pageStart) && detail.pageStart > 0 && detail.pageEnd === detail.pageStart + 1) {
    return { excerptPage: detail.pageStart, excerptEndPage: detail.pageEnd }
  }
  return detail.routingReason === 'local_evidence_paragraph'
    ? { paragraphSha256: hasLiteralEvidence(detail) ? detail.evidenceFingerprint || '' : '' }
    : { excerptPage: literalExcerptPage(detail) }
}

export function hasLiteralEvidence(detail: CiteDetail): boolean {
  if (detail.isInpaper || detail.citationRoute !== 'system_a') return false
  if (detail.evidenceSource === 'verified_source_excerpt') return true
  // Local excerpts can have only a page or a block. Preserve their text
  // without upgrading their source classification or verification status.
  return detail.evidenceSource === 'local_evidence_excerpt'
    && Boolean(detail.sourcePath && detail.evidenceQuote && (detail.pageStart || detail.blockId || detail.anchorId || detail.headingPath))
    && detail.evidenceQuote === detail.readerEvidenceQuote
}

export function preserveOccurrenceEvidence(current: CiteDetail, enriched: CiteDetail): CiteDetail {
  // Bibliographic metadata is shared by a paper. The passage and its
  // reader target belong to this particular occurrence of a citation.
  if (!hasLiteralEvidence(current)) return enriched
  if (current.evidenceSource === 'verified_source_excerpt' && (
    !current.sourcePath || !current.blockId || !current.anchorId || !current.headingPath
    || !current.pageStart || !current.pageEnd || !current.evidenceQuote
  )) return enriched
  return {
    ...enriched,
    anchor: current.anchor,
    num: current.num,
    displayNum: current.displayNum,
    displayNums: current.displayNums,
    isInpaper: current.isInpaper,
    citationRoute: current.citationRoute,
    sourcePath: current.sourcePath,
    sourceName: current.sourceName,
    blockId: current.blockId,
    anchorId: current.anchorId,
    anchorKind: current.anchorKind,
    headingPath: current.headingPath,
    pageStart: current.pageStart,
    pageEnd: current.pageEnd,
    evidenceSource: current.evidenceSource,
    evidenceFingerprint: current.evidenceFingerprint,
    routingReason: current.routingReason,
    evidenceQuote: current.evidenceQuote,
    readerEvidenceQuote: current.readerEvidenceQuote,
    answerClaim: current.answerClaim,
    cardClaim: current.cardClaim,
    cardEvidence: current.cardEvidence,
    cardLocator: current.cardLocator,
    cardView: current.cardView,
  }
}
