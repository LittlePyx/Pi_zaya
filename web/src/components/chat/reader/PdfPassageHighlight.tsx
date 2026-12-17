import type { ContinuedQuote } from './continuedQuote'
import { Tag } from 'antd'
import type { SourcePdfPageInfo } from '../../../api/figures'
import { useT } from '../../../i18n'

interface HighlightProps {
  info: SourcePdfPageInfo | null
  inline?: boolean
}

export function PdfMatchBadge({ info, inline, continuation }: HighlightProps & { continuation?: ContinuedQuote }) {
  const S = useT()
  if (!info?.available) return null
  const kind = info.highlight_match_kind
  const count = info.highlight_boxes?.length || 0
  const labels = {
    ambiguous: S.reader_pdf_ambiguous,
    none: S.reader_pdf_not_found,
    partial: count ? S.reader_pdf_partial : '',
    passage: count ? (continuation
      ? S.reader_pdf_continued.replace('{n}', String(info.page - continuation.page + 1)) : S.reader_pdf_passage) : '',
  }
  const legacy = count && !inline ? S.reader_pdf_highlight_matched.replace('{n}', String(count)) : ''
  const label = kind ? labels[kind] : legacy
  return label ? (
    <Tag color={kind === 'passage' ? 'blue' : 'gold'} role="status" data-match={kind}
      data-testid={inline ? 'reader-inline-pdf-highlight-badge' : 'reader-pdf-highlight-badge'}>
      {label}
    </Tag>
  ) : null
}

export function PdfPassageHighlight({ info, inline }: HighlightProps) {
  if (!info?.highlight_boxes?.length) return null
  const boxes = info.highlight_boxes
  const prefix = inline ? 'reader-inline-pdf' : 'reader-pdf'
  return (
    <div className="kb-reader-pdf-highlight-layer" aria-hidden="true" data-match={info.highlight_match_kind}
      data-testid={inline ? 'reader-inline-pdf-highlights' : 'reader-pdf-highlight-layer'}>
      {boxes.map((box, idx) => (
        <div key={idx} className="kb-reader-pdf-highlight-box" data-testid={`${prefix}-highlight-box`}
          style={{
            left: `${box.x * 100}%`, top: `${box.y * 100}%`,
            width: `${box.w * 100}%`, height: `${box.h * 100}%`,
          }}
        />
      ))}
    </div>
  )
}
