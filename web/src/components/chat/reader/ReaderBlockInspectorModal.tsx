import { useCallback, useEffect, useState } from 'react'
import { Alert, Button, Empty, Modal, Space, Spin, Tag } from 'antd'
import {
  AimOutlined,
  BulbOutlined,
  ColumnWidthOutlined,
  EyeOutlined,
  FilePdfOutlined,
  LeftOutlined,
  MessageOutlined,
  RightOutlined,
  ZoomInOutlined,
  ZoomOutOutlined,
} from '@ant-design/icons'
import {
  figuresApi,
  type InspectedCitationFigure,
  type PdfPageSubpanel,
  type SourcePdfPageInfo,
} from '../../../api/figures'
import { usePdfEyeCareDarkFilter } from './useReaderKeyboardShortcuts'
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
  onSendToChat?: (prompt: string) => void
}

export function ReaderBlockInspectorModal({
  target,
  onClose,
  onSendToChat,
}: Props) {
  const S = useT()
  const [activeMode, setActiveMode] = useState<'pdf' | 'vision'>('pdf')
  const [currentPage, setCurrentPage] = useState(1)
  const [anchorPage, setAnchorPage] = useState(1)
  const [hdZoom, setHdZoom] = useState(false)
  const [dualPageSpread, setDualPageSpread] = useState(false)
  const [activeSubpanel, setActiveSubpanel] = useState<string>('')
  const [showHighlightBoxes, setShowHighlightBoxes] = useState(true)
  const [eyeCareDark, toggleEyeCareDark] = usePdfEyeCareDarkFilter()
  const [pageInfo, setPageInfo] = useState<SourcePdfPageInfo | null>(null)
  const [pageLoading, setPageLoading] = useState(false)
  const [pageBlobUrl, setPageBlobUrl] = useState('')
  const [companionPageBlobUrl, setCompanionPageBlobUrl] = useState('')
  const [pageError, setPageError] = useState('')

  const [visionLoading, setVisionLoading] = useState(false)
  const [visionError, setVisionError] = useState('')
  const [visionResult, setVisionResult] = useState<InspectedCitationFigure | null>(null)

  useEffect(() => {
    if (!target) return
    const initialPage = Math.max(1, Math.floor(target.page || 1))
    setActiveMode(target.mode)
    setCurrentPage(initialPage)
    setAnchorPage(initialPage)
    setHdZoom(false)
    setDualPageSpread(false)
    setActiveSubpanel('')
    setShowHighlightBoxes(true)
    setPageInfo(null)
    setPageError('')
    setVisionResult(null)
    setVisionError('')
  }, [target])

  useEffect(() => {
    setActiveSubpanel('')
  }, [currentPage])

  useEffect(() => {
    if (!target || activeMode !== 'pdf') return undefined
    let cancelled = false
    const controller = new AbortController()
    setPageLoading(true)
    setPageError('')

    const highlightQuery = currentPage === anchorPage ? String(target.snippet || '').trim() : ''

    const run = async () => {
      const info = await figuresApi.pageInfo({
        source_path: target.sourcePath,
        page: currentPage,
        highlight_text: highlightQuery || undefined,
        include_markdown: true,
      })
      if (cancelled) return
      setPageInfo(info)
      if (!info.available) {
        setPageLoading(false)
        setPageBlobUrl('')
        setCompanionPageBlobUrl('')
        return
      }
      if (info.page !== currentPage) {
        setCurrentPage(info.page)
      }
      try {
        const dpi = hdZoom || Boolean(activeSubpanel) ? 240 : 160
        const srcId = info.source_id || target.sourcePath
        const blobUrl = await figuresApi.fetchPageBlobUrl({
          source_path: srcId,
          page: info.page,
          dpi,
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

        if (dualPageSpread && info.page_count > 1 && info.page < info.page_count) {
          const nextBlob = await figuresApi.fetchPageBlobUrl({
            source_path: srcId,
            page: info.page + 1,
            dpi: 160,
            signal: controller.signal,
          })
          if (cancelled) {
            URL.revokeObjectURL(nextBlob)
            return
          }
          setCompanionPageBlobUrl((prev) => {
            if (prev) URL.revokeObjectURL(prev)
            return nextBlob
          })
        } else {
          setCompanionPageBlobUrl((prev) => {
            if (prev) URL.revokeObjectURL(prev)
            return ''
          })
        }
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
  }, [activeMode, activeSubpanel, anchorPage, currentPage, dualPageSpread, hdZoom, target])

  useEffect(() => {
    return () => {
      if (pageBlobUrl) URL.revokeObjectURL(pageBlobUrl)
    }
  }, [pageBlobUrl])

  useEffect(() => {
    return () => {
      if (companionPageBlobUrl) URL.revokeObjectURL(companionPageBlobUrl)
    }
  }, [companionPageBlobUrl])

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
        setAnchorPage(res.page)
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
  const highlightBoxes = pageInfo?.highlight_boxes || []
  const subpanels: PdfPageSubpanel[] = pageInfo?.subpanels || []
  const selectedPanel = subpanels.find((p) => p.label === activeSubpanel) || null
  const canShowCompanionSpread = Boolean(dualPageSpread && pageCount > 1 && currentPage < pageCount && companionPageBlobUrl)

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

  const displayedMarkdownSnippet = target
    ? (
      currentPage === anchorPage && target.snippet
        ? target.snippet
        : (pageInfo?.markdown_page_text || target.snippet || '')
    )
    : ''

  return (
    <Modal
      open={open}
      onCancel={onClose}
      footer={null}
      width={canShowCompanionSpread ? 1280 : 1040}
      destroyOnHidden
      title={(
        <Space size={8} wrap>
          <span>{modalTitle}</span>
          {badgeLabel ? <Tag color="blue">{badgeLabel}</Tag> : null}
          {currentPage > 0 ? (
            <Tag>
              {canShowCompanionSpread
                ? `p. ${currentPage}–${currentPage + 1}${pageCount > 0 ? ` / ${pageCount}` : ''}`
                : `p. ${currentPage}${pageCount > 0 ? ` / ${pageCount}` : ''}`}
            </Tag>
          ) : null}
          {activeMode === 'pdf' && highlightBoxes.length > 0 ? (
            <Tag color="gold" data-testid="reader-pdf-highlight-badge">
              {(S.reader_pdf_highlight_matched || 'Located on page ({n})').replace('{n}', String(highlightBoxes.length))}
            </Tag>
          ) : null}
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
                    type={dualPageSpread ? 'primary' : 'default'}
                    ghost={dualPageSpread}
                    icon={<ColumnWidthOutlined />}
                    disabled={pageCount <= 1 || currentPage >= pageCount}
                    onClick={() => setDualPageSpread((v) => !v)}
                    data-testid="reader-pdf-dual-page-toggle"
                  >
                    双页并排
                  </Button>
                  <Button
                    size="small"
                    type={eyeCareDark ? 'primary' : 'default'}
                    ghost={eyeCareDark}
                    icon={<BulbOutlined />}
                    onClick={toggleEyeCareDark}
                    data-testid="reader-pdf-invert-toggle"
                  >
                    {S.reader_pdf_eye_care || '护眼反色'}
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
                  {highlightBoxes.length > 0 ? (
                    <Button
                      size="small"
                      type={showHighlightBoxes ? 'primary' : 'default'}
                      ghost={showHighlightBoxes}
                      icon={<AimOutlined />}
                      onClick={() => setShowHighlightBoxes((v) => !v)}
                      data-testid="reader-pdf-highlight-toggle"
                    >
                      {showHighlightBoxes
                        ? (S.reader_pdf_hide_highlight || 'Hide Highlight')
                        : (S.reader_pdf_show_highlight || 'Show Highlight')}
                    </Button>
                  ) : null}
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
            {onSendToChat && target.followupPrompt ? (
              <Button
                size="small"
                type="primary"
                icon={<MessageOutlined />}
                onClick={() => {
                  onSendToChat(target.followupPrompt || '')
                  onClose()
                }}
                data-testid="reader-inspector-send-chat"
              >
                {S.reader_send_followup_chat || 'Ask in Chat'}
              </Button>
            ) : null}
          </div>

          {activeMode === 'pdf' && subpanels.length > 0 ? (
            <div
              className="kb-reader-subpanel-bar"
              data-testid="reader-pdf-subpanel-bar"
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 6,
                flexWrap: 'wrap',
                marginBottom: 10,
                padding: '6px 10px',
                borderRadius: 8,
                background: 'var(--bg-elevated, rgba(0,0,0,0.03))',
              }}
            >
              <span style={{ fontSize: 12, fontWeight: 600 }}>子图面板聚焦：</span>
              <Button
                size="small"
                type={!activeSubpanel ? 'primary' : 'default'}
                onClick={() => setActiveSubpanel('')}
              >
                整页
              </Button>
              {subpanels.map((panel) => (
                <Button
                  key={panel.label}
                  size="small"
                  type={activeSubpanel === panel.label ? 'primary' : 'default'}
                  title={panel.description || `聚焦子图 (${panel.label})`}
                  data-testid={`reader-pdf-subpanel-${panel.label}`}
                  onClick={() => setActiveSubpanel((cur) => (cur === panel.label ? '' : panel.label))}
                >
                  ({panel.label})
                </Button>
              ))}
              {selectedPanel?.description ? (
                <span style={{ fontSize: 12, opacity: 0.82, marginLeft: 4 }}>
                  ({selectedPanel.label}) {selectedPanel.description}
                </span>
              ) : null}
            </div>
          ) : null}

          <div className="kb-reader-inspector-grid">
            <div className="kb-reader-inspector-context">
              <div className="kb-reader-inspector-context-head">
                {currentPage === anchorPage && target.snippet
                  ? (S.reader_pdf_extracted_context || 'Extracted block context')
                  : `${S.reader_pdf_page_markdown || 'Extracted page Markdown'} · p.${currentPage}`}
              </div>
              <div className="kb-reader-inspector-context-meta">
                {target.sourceName}
                {target.headingPath && currentPage === anchorPage ? ` · ${target.headingPath}` : ''}
              </div>
              {displayedMarkdownSnippet ? (
                <div className="kb-reader-inspector-context-snippet">
                  {displayedMarkdownSnippet}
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
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                    {selectedPanel ? (
                      <div
                        data-testid="reader-pdf-subpanel-zoom"
                        style={{
                          border: '2px solid #06b6d4',
                          borderRadius: 10,
                          padding: 8,
                          background: 'var(--bg-elevated, rgba(6,182,212,0.04))',
                          overflow: 'hidden',
                        }}
                      >
                        <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 6, color: '#0891b2' }}>
                          放大检视子图 ({selectedPanel.label})
                          {selectedPanel.description ? ` · ${selectedPanel.description}` : ''}
                        </div>
                        <div
                          style={{
                            position: 'relative',
                            width: '100%',
                            height: 250,
                            overflow: 'hidden',
                            borderRadius: 6,
                          }}
                        >
                          <img
                            src={pageBlobUrl}
                            alt={`Subpanel (${selectedPanel.label})`}
                            className={eyeCareDark ? 'is-dark-inverted' : ''}
                            style={{
                              position: 'absolute',
                              width: `${Math.round(100 / Math.max(0.2, selectedPanel.box.w))}%`,
                              maxWidth: 'none',
                              left: `-${Math.round((selectedPanel.box.x / Math.max(0.2, selectedPanel.box.w)) * 100)}%`,
                              top: `-${Math.round((selectedPanel.box.y / Math.max(0.2, selectedPanel.box.h)) * 250)}px`,
                            }}
                          />
                        </div>
                      </div>
                    ) : null}

                    <div
                      data-testid={canShowCompanionSpread ? 'reader-pdf-dual-page-spread' : undefined}
                      style={
                        canShowCompanionSpread
                          ? { display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12, alignItems: 'start' }
                          : undefined
                      }
                    >
                      <div className={`kb-reader-pdf-canvas-wrap ${hdZoom ? 'is-hd' : ''}`}>
                        <img
                          src={pageBlobUrl}
                          alt={`${target.sourceName} p.${currentPage}`}
                          className={`kb-reader-pdf-page-img ${eyeCareDark ? 'is-dark-inverted' : ''}`}
                          data-testid="reader-pdf-page-image"
                        />
                        {showHighlightBoxes && highlightBoxes.length > 0 ? (
                          <div
                            className="kb-reader-pdf-highlight-layer"
                            data-testid="reader-pdf-highlight-layer"
                          >
                            {highlightBoxes.map((box, idx) => (
                              <div
                                key={`${idx}:${box.x}:${box.y}`}
                                className="kb-reader-pdf-highlight-box"
                                style={{
                                  left: `${Math.max(0, Math.min(100, box.x * 100))}%`,
                                  top: `${Math.max(0, Math.min(100, box.y * 100))}%`,
                                  width: `${Math.max(0.5, Math.min(100, box.w * 100))}%`,
                                  height: `${Math.max(0.5, Math.min(100, box.h * 100))}%`,
                                }}
                                data-testid="reader-pdf-highlight-box"
                              />
                            ))}
                          </div>
                        ) : null}
                        {selectedPanel ? (
                          <div className="kb-reader-pdf-highlight-layer" style={{ pointerEvents: 'none' }}>
                            <div
                              data-testid="reader-pdf-subpanel-box"
                              style={{
                                position: 'absolute',
                                left: `${Math.max(0, Math.min(100, selectedPanel.box.x * 100))}%`,
                                top: `${Math.max(0, Math.min(100, selectedPanel.box.y * 100))}%`,
                                width: `${Math.max(5, Math.min(100, selectedPanel.box.w * 100))}%`,
                                height: `${Math.max(5, Math.min(100, selectedPanel.box.h * 100))}%`,
                                border: '2px solid #06b6d4',
                                background: 'rgba(6, 182, 212, 0.14)',
                                borderRadius: 4,
                              }}
                            />
                          </div>
                        ) : null}
                      </div>

                      {canShowCompanionSpread ? (
                        <div className="kb-reader-pdf-canvas-wrap">
                          <img
                            src={companionPageBlobUrl}
                            alt={`${target.sourceName} p.${currentPage + 1}`}
                            className={`kb-reader-pdf-page-img ${eyeCareDark ? 'is-dark-inverted' : ''}`}
                            data-testid="reader-pdf-companion-page-image"
                          />
                        </div>
                      ) : null}
                    </div>
                  </div>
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
