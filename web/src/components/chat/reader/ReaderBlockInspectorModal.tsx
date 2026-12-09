import { useCallback, useEffect, useState } from 'react'
import { Alert, Button, Empty, Modal, Space, Spin, Tag } from 'antd'
import { EyeOutlined, FilePdfOutlined, LeftOutlined, MessageOutlined, RightOutlined, ZoomInOutlined, ZoomOutOutlined } from '@ant-design/icons'
import { figuresApi, type InspectedCitationFigure, type SourcePdfPageInfo } from '../../../api/figures'
import { useT } from '../../../i18n'

export interface ReaderInspectableBlock {
  mode: 'pdf' | 'vision'
  sourcePath: string
  sourceName: string
  kind: 'figure' | 'table' | 'equation' | 'page'
  blockId?: string
  anchorId?: string
  number?: number
  page: number
  headingPath?: string
  snippet?: string
  followupPrompt: string
}

interface Props {
  target: ReaderInspectableBlock | null
  onClose: () => void
  onSendToChat: (prompt: string) => void
}

export function ReaderBlockInspectorModal({
  target,
  onClose,
  onSendToChat,
}: Props) {
  const S = useT()
  const [activeMode, setActiveMode] = useState<'pdf' | 'vision'>('pdf')
  const [currentPage, setCurrentPage] = useState(1)
  const [hdZoom, setHdZoom] = useState(false)
  const [pageInfo, setPageInfo] = useState<SourcePdfPageInfo | null>(null)
  const [pageLoading, setPageLoading] = useState(false)
  const [pageBlobUrl, setPageBlobUrl] = useState('')
  const [pageError, setPageError] = useState('')

  const [visionLoading, setVisionLoading] = useState(false)
  const [visionError, setVisionError] = useState('')
  const [visionResult, setVisionResult] = useState<InspectedCitationFigure | null>(null)

  useEffect(() => {
    if (!target) return
    setActiveMode(target.mode)
    setCurrentPage(Math.max(1, Math.floor(target.page || 1)))
    setHdZoom(false)
    setPageInfo(null)
    setPageError('')
    setVisionResult(null)
    setVisionError('')
  }, [target])

  useEffect(() => {
    if (!target || activeMode !== 'pdf') return undefined
    let cancelled = false
    const controller = new AbortController()
    setPageLoading(true)
    setPageError('')

    const run = async () => {
      const info = await figuresApi.pageInfo({
        source_path: target.sourcePath,
        page: currentPage,
      })
      if (cancelled) return
      setPageInfo(info)
      if (!info.available) {
        setPageLoading(false)
        setPageBlobUrl('')
        return
      }
      if (info.page !== currentPage) {
        setCurrentPage(info.page)
      }
      try {
        const blobUrl = await figuresApi.fetchPageBlobUrl({
          source_path: info.source_id || target.sourcePath,
          page: info.page,
          dpi: hdZoom ? 240 : 160,
          signal: controller.signal,
        })
        if (cancelled) {
          URL.revokeObjectURL(blobUrl)
          return
        }
        setPageBlobUrl((prev) => {
          if (prev) URL.revokeObjectURL(prev)
          return blobUrl
        })
      } catch (err) {
        if (!cancelled) {
          setPageError(err instanceof Error ? err.message : String(err || 'Failed to render PDF page'))
        }
      } finally {
        if (!cancelled) setPageLoading(false)
      }
    }

    void run()
    return () => {
      cancelled = true
      controller.abort()
    }
  }, [activeMode, currentPage, hdZoom, target])

  useEffect(() => {
    return () => {
      if (pageBlobUrl) URL.revokeObjectURL(pageBlobUrl)
    }
  }, [pageBlobUrl])

  const runVisionInspect = useCallback(async () => {
    if (!target || target.kind !== 'figure') return
    setVisionLoading(true)
    setVisionError('')
    try {
      const res = await figuresApi.inspect({
        source_path: target.sourcePath,
        figure_num: target.number && target.number > 0 ? target.number : undefined,
        block_id: target.blockId,
        anchor_id: target.anchorId,
        heading_path: target.headingPath,
        evidence_quote: target.snippet,
      })
      setVisionResult(res)
      if (res.page && res.page > 0 && (!target.page || target.page <= 1)) {
        setCurrentPage(res.page)
      }
    } catch (err) {
      setVisionError(err instanceof Error ? err.message : String(err || 'Figure inspection failed'))
    } finally {
      setVisionLoading(false)
    }
  }, [target])

  useEffect(() => {
    if (!target || activeMode !== 'vision' || target.kind !== 'figure') return
    if (visionResult || visionLoading) return
    void runVisionInspect()
  }, [activeMode, runVisionInspect, target, visionLoading, visionResult])

  useEffect(() => {
    if (!target || activeMode !== 'pdf') return undefined
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'ArrowLeft' && currentPage > 1) {
        setCurrentPage((p) => Math.max(1, p - 1))
      } else if (event.key === 'ArrowRight' && pageInfo?.page_count && currentPage < pageInfo.page_count) {
        setCurrentPage((p) => Math.min(pageInfo.page_count, p + 1))
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [activeMode, currentPage, pageInfo?.page_count, target])

  const open = Boolean(target)
  const pageCount = Number(pageInfo?.page_count || 0)
  const modalTitle = activeMode === 'vision'
    ? (S.reader_vision_modal_title || 'Multimodal Figure Inspection')
    : (S.reader_pdf_modal_title || 'Original PDF Page Comparison')

  const badgeLabel = target
    ? (
      target.kind === 'figure'
        ? `Fig.${target.number ? ` ${target.number}` : ''}`
        : target.kind === 'table'
          ? `Table${target.number ? ` ${target.number}` : ''}`
          : target.kind === 'equation'
            ? `Eq.${target.number ? ` (${target.number})` : ''}`
            : `p. ${currentPage}`
    )
    : ''

  return (
    <Modal
      open={open}
      onCancel={onClose}
      footer={null}
      width={980}
      destroyOnHidden
      title={(
        <Space size={8} wrap>
          <span>{modalTitle}</span>
          {badgeLabel ? <Tag color="blue">{badgeLabel}</Tag> : null}
          {currentPage > 0 ? <Tag>{`p. ${currentPage}${pageCount > 0 ? ` / ${pageCount}` : ''}`}</Tag> : null}
        </Space>
      )}
    >
      {target ? (
        <div data-testid="reader-block-inspector-modal">
          <div className="kb-reader-inspector-toolbar">
            <Space size={8} wrap>
              {activeMode === 'pdf' ? (
                <>
                  <Button
                    size="small"
                    icon={<LeftOutlined />}
                    disabled={currentPage <= 1 || pageLoading}
                    onClick={() => setCurrentPage((p) => Math.max(1, p - 1))}
                    data-testid="reader-pdf-prev-page"
                  >
                    {S.reader_pdf_prev_page || 'Prev'}
                  </Button>
                  <span data-testid="reader-pdf-page-indicator">
                    {pageCount > 0 ? `${currentPage} / ${pageCount}` : String(currentPage)}
                  </span>
                  <Button
                    size="small"
                    icon={<RightOutlined />}
                    disabled={(pageCount > 0 && currentPage >= pageCount) || pageLoading}
                    onClick={() => setCurrentPage((p) => (pageCount > 0 ? Math.min(pageCount, p + 1) : p + 1))}
                    data-testid="reader-pdf-next-page"
                  >
                    {S.reader_pdf_next_page || 'Next'}
                  </Button>
                  <Button
                    size="small"
                    icon={hdZoom ? <ZoomOutOutlined /> : <ZoomInOutlined />}
                    onClick={() => setHdZoom((z) => !z)}
                    data-testid="reader-pdf-zoom-toggle"
                  >
                    {hdZoom
                      ? (S.reader_pdf_standard_zoom || 'Standard 160 DPI')
                      : (S.reader_pdf_hd_zoom || 'HD 240 DPI')}
                  </Button>
                </>
              ) : null}
              {target.kind === 'figure' ? (
                <Button
                  size="small"
                  icon={activeMode === 'vision' ? <FilePdfOutlined /> : <EyeOutlined />}
                  onClick={() => setActiveMode((m) => (m === 'vision' ? 'pdf' : 'vision'))}
                  data-testid="reader-inspector-switch-mode"
                >
                  {activeMode === 'vision'
                    ? (S.reader_switch_to_pdf_view || 'View PDF Page')
                    : (S.reader_switch_to_vision_view || 'AI Figure Reading')}
                </Button>
              ) : null}
            </Space>
            <Button
              size="small"
              type="primary"
              icon={<MessageOutlined />}
              onClick={() => {
                onSendToChat(target.followupPrompt)
                onClose()
              }}
              data-testid="reader-inspector-send-chat"
            >
              {S.reader_send_followup_chat || 'Ask in Chat'}
            </Button>
          </div>

          <div className="kb-reader-inspector-grid">
            <div className="kb-reader-inspector-context">
              <div className="kb-reader-inspector-context-head">
                {S.reader_pdf_extracted_context || 'Extracted block context'}
              </div>
              <div className="kb-reader-inspector-context-meta">
                {target.sourceName}
                {target.headingPath ? ` · ${target.headingPath}` : ''}
              </div>
              {target.snippet ? (
                <div className="kb-reader-inspector-context-snippet">
                  {target.snippet}
                </div>
              ) : null}
            </div>

            <div className="kb-reader-inspector-stage">
              {activeMode === 'pdf' ? (
                pageLoading ? (
                  <div className="flex h-64 items-center justify-center">
                    <Spin />
                  </div>
                ) : pageError ? (
                  <Alert type="warning" showIcon message={pageError} />
                ) : pageInfo && !pageInfo.available ? (
                  <Empty description={S.reader_pdf_unavailable || 'No local source PDF file was found.'} />
                ) : pageBlobUrl ? (
                  <img
                    src={pageBlobUrl}
                    alt={`${target.sourceName} p.${currentPage}`}
                    className={`kb-reader-pdf-page-img ${hdZoom ? 'is-hd' : ''}`}
                    data-testid="reader-pdf-page-image"
                  />
                ) : null
              ) : visionLoading ? (
                <div className="flex h-64 items-center justify-center">
                  <Spin />
                </div>
              ) : visionError ? (
                <Alert type="warning" showIcon message={visionError} />
              ) : visionResult ? (
                <div className="kb-reader-vision-body" data-testid="reader-vision-analysis">
                  {visionResult.asset_url ? (
                    <img
                      src={visionResult.asset_url}
                      alt={visionResult.figure_label || 'Figure'}
                      className="kb-reader-pdf-page-img mb-3"
                    />
                  ) : null}
                  {visionResult.model ? (
                    <div className="mb-2">
                      <Tag color="geekblue">{visionResult.model}</Tag>
                      {visionResult.figure_label ? <Tag>{visionResult.figure_label}</Tag> : null}
                    </div>
                  ) : null}
                  <div>{visionResult.analysis}</div>
                </div>
              ) : null}
            </div>
          </div>
        </div>
      ) : null}
    </Modal>
  )
}
