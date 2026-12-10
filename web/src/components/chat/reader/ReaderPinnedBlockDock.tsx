import { useState } from 'react'
import { AimOutlined, CloseOutlined, DownOutlined, FilePdfOutlined, PushpinFilled, UpOutlined } from '@ant-design/icons'
import { useT } from '../../../i18n'
import type { ReaderInspectableBlock } from './ReaderBlockInspectorModal'

export interface ReaderPinnedBlock {
  id: string
  kind: 'figure' | 'table' | 'equation'
  label: string
  page: number
  headingPath?: string
  imageUrl?: string
  previewHtml?: string
  snippet: string
  blockId?: string
  anchorId?: string
  inspectorTarget: ReaderInspectableBlock
}

interface ReaderPinnedBlockDockProps {
  pinned: ReaderPinnedBlock | null
  onJumpToBlock: (pinned: ReaderPinnedBlock) => void
  onOpenPdf: (target: ReaderInspectableBlock) => void
  onClose: () => void
}

export function ReaderPinnedBlockDock({
  pinned,
  onJumpToBlock,
  onOpenPdf,
  onClose,
}: ReaderPinnedBlockDockProps) {
  const S = useT()
  const [collapsed, setCollapsed] = useState(false)

  if (!pinned) return null

  return (
    <div className="kb-reader-pinned-dock" data-testid="reader-pinned-dock">
      <div className="kb-reader-pinned-header">
        <div className="kb-reader-pinned-title">
          <PushpinFilled className="kb-reader-pinned-icon" />
          <span className="kb-reader-pinned-badge">{pinned.label}</span>
          {pinned.page > 0 ? (
            <span className="kb-reader-pinned-meta">{`p.${pinned.page}`}</span>
          ) : null}
          {pinned.headingPath ? (
            <span className="kb-reader-pinned-heading" title={pinned.headingPath}>
              {pinned.headingPath}
            </span>
          ) : null}
        </div>
        <div className="kb-reader-pinned-actions">
          <button
            type="button"
            className="kb-reader-pinned-btn"
            onClick={() => onJumpToBlock(pinned)}
            title={S.reader_pinned_jump_title || 'Scroll back to this block in the paper'}
            data-testid="reader-pinned-jump"
          >
            <AimOutlined />
            <span>{S.reader_pinned_jump || 'Locate'}</span>
          </button>
          <button
            type="button"
            className="kb-reader-pinned-btn"
            onClick={() => onOpenPdf(pinned.inspectorTarget)}
            title={S.reader_block_pdf_title || 'View original PDF page'}
            data-testid="reader-pinned-open-pdf"
          >
            <FilePdfOutlined />
            <span>{S.reader_block_pdf || 'PDF Page'}</span>
          </button>
          <button
            type="button"
            className="kb-reader-pinned-btn"
            onClick={() => setCollapsed((v) => !v)}
            title={collapsed
              ? (S.reader_pinned_expand || 'Expand pinned reference')
              : (S.reader_pinned_collapse || 'Collapse pinned reference')}
            data-testid="reader-pinned-collapse"
          >
            {collapsed ? <DownOutlined /> : <UpOutlined />}
            <span>
              {collapsed
                ? (S.reader_pinned_expand || 'Expand')
                : (S.reader_pinned_collapse || 'Fold')}
            </span>
          </button>
          <button
            type="button"
            className="kb-reader-pinned-btn is-close"
            onClick={onClose}
            title={S.reader_block_unpin || 'Unpin'}
            aria-label={S.reader_block_unpin || 'Unpin'}
            data-testid="reader-pinned-close"
          >
            <CloseOutlined />
          </button>
        </div>
      </div>

      {!collapsed ? (
        <div className="kb-reader-pinned-body" data-testid="reader-pinned-body">
          {pinned.kind === 'figure' && pinned.imageUrl ? (
            <div className="kb-reader-pinned-figure">
              <img
                src={pinned.imageUrl}
                alt={pinned.label}
                className="kb-reader-pinned-img"
              />
              {pinned.snippet ? (
                <div className="kb-reader-pinned-caption">{pinned.snippet}</div>
              ) : null}
            </div>
          ) : pinned.previewHtml ? (
            <div
              className="kb-reader-pinned-html kb-markdown"
              dangerouslySetInnerHTML={{ __html: pinned.previewHtml }}
            />
          ) : (
            <div className="kb-reader-pinned-caption">{pinned.snippet}</div>
          )}
        </div>
      ) : null}
    </div>
  )
}
