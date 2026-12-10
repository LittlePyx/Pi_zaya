import { useEffect, useMemo, useState } from 'react'
import { Button, Modal, Spin } from 'antd'
import { LeftOutlined, ReloadOutlined, RightOutlined, ZoomInOutlined } from '@ant-design/icons'
import { figuresApi, type SourcePdfPageInfo } from '../../api/figures'
import type { LibraryFileItem } from '../../api/library'
import { conversionTargetedRepairPages, stripKnownSourceExt } from './libraryPageUtils'
import './LibraryQualityPageCompareModal.css'

type LibraryQualityPageCompareModalProps = {
  open: boolean
  item: LibraryFileItem | null
  initialPage?: number
  repairing?: boolean
  S: Record<string, string>
  onClose: () => void
  onRepairQuality?: (item: LibraryFileItem) => void
}

function LibraryQualityPageCompareBody({
  item,
  sourcePath,
  defaultPage,
  problemPages,
  repairing,
  S,
  onRepairQuality,
}: {
  item: LibraryFileItem
  sourcePath: string
  defaultPage: number
  problemPages: number[]
  repairing: boolean
  S: Record<string, string>
  onRepairQuality?: (item: LibraryFileItem) => void
}) {
  const [currentPage, setCurrentPage] = useState<number>(defaultPage)
  const [dpi, setDpi] = useState<160 | 240>(160)
  const [pageInfo, setPageInfo] = useState<SourcePdfPageInfo | null>(null)
  const [resolvedInfoKey, setResolvedInfoKey] = useState('')
  const [pdfState, setPdfState] = useState<{ key: string; url: string; error: string }>({
    key: '',
    url: '',
    error: '',
  })

  const infoRequestKey = `${sourcePath}::${currentPage}`
  const loadingInfo = resolvedInfoKey !== infoRequestKey
  const pdfAvailable = pageInfo ? pageInfo.available : true
  const imageRequestKey = `${sourcePath}::${currentPage}::${dpi}`
  const loadingImage = pdfAvailable && pdfState.key !== imageRequestKey

  useEffect(() => {
    let cancelled = false
    void figuresApi
      .pageInfo({
        source_path: sourcePath,
        page: currentPage,
        include_markdown: true,
      })
      .then((info) => {
        if (cancelled) return
        setPageInfo(info)
        setResolvedInfoKey(`${sourcePath}::${info.available && info.page > 0 ? info.page : currentPage}`)
        if (info.available && info.page > 0 && info.page !== currentPage) {
          setCurrentPage(info.page)
        }
      })
    return () => {
      cancelled = true
    }
  }, [sourcePath, currentPage])

  useEffect(() => {
    if (!pdfAvailable) return
    const controller = new AbortController()
    const reqKey = `${sourcePath}::${currentPage}::${dpi}`
    let activeUrl = ''
    void figuresApi
      .fetchPageBlobUrl({
        source_path: sourcePath,
        page: currentPage,
        dpi,
        signal: controller.signal,
      })
      .then((blobUrl) => {
        if (controller.signal.aborted) {
          URL.revokeObjectURL(blobUrl)
          return
        }
        activeUrl = blobUrl
        setPdfState((prev) => {
          if (prev.url && prev.url !== blobUrl) URL.revokeObjectURL(prev.url)
          return { key: reqKey, url: blobUrl, error: '' }
        })
      })
      .catch((err) => {
        if (controller.signal.aborted) return
        setPdfState((prev) => {
          if (prev.url) URL.revokeObjectURL(prev.url)
          return {
            key: reqKey,
            url: '',
            error: err instanceof Error ? err.message : S.lib_compare_pdf_unavailable,
          }
        })
      })

    return () => {
      controller.abort()
      if (activeUrl) {
        URL.revokeObjectURL(activeUrl)
      }
    }
  }, [sourcePath, currentPage, dpi, pdfAvailable, S.lib_compare_pdf_unavailable])

  const pageCount = Math.max(pageInfo?.page_count || 0, currentPage, ...(problemPages.length ? problemPages : [1]))
  const markdownSlice = String(pageInfo?.markdown_page_text || '').trim()
  const markdownLineCount = markdownSlice ? markdownSlice.split(/\r?\n/).length : 0
  const pdfBlobUrl = pdfAvailable && pdfState.key === imageRequestKey ? pdfState.url : ''
  const imageError = pdfState.key === imageRequestKey ? pdfState.error : ''

  return (
    <div data-testid="library-quality-compare-modal">
      <div className="kb-lib-compare-toolbar">
        <div className="kb-lib-compare-nav">
          <Button
            size="small"
            icon={<LeftOutlined />}
            disabled={currentPage <= 1}
            data-testid="library-compare-page-prev"
            onClick={() => setCurrentPage((p) => Math.max(1, p - 1))}
          />
          <span className="kb-lib-compare-page-indicator" data-testid="library-compare-page-indicator">
            {`P${currentPage}${pageInfo?.page_count ? ` / ${pageInfo.page_count}` : ''}`}
          </span>
          <Button
            size="small"
            icon={<RightOutlined />}
            disabled={pageInfo?.page_count ? currentPage >= pageInfo.page_count : currentPage >= pageCount}
            data-testid="library-compare-page-next"
            onClick={() => setCurrentPage((p) => p + 1)}
          />
          <Button
            size="small"
            icon={<ZoomInOutlined />}
            data-testid="library-compare-dpi-toggle"
            onClick={() => setDpi((prev) => (prev === 160 ? 240 : 160))}
          >
            {`${dpi} DPI`}
          </Button>
        </div>

        {onRepairQuality && problemPages.length > 0 ? (
          <Button
            size="small"
            type="primary"
            icon={<ReloadOutlined />}
            loading={repairing}
            disabled={item.task_state !== 'idle'}
            data-testid="library-compare-repair-btn"
            onClick={() => onRepairQuality(item)}
          >
            {S.lib_btn_repair_target_pages.replace('{pages}', problemPages.slice(0, 6).join(', '))}
          </Button>
        ) : null}
      </div>

      {problemPages.length > 0 ? (
        <div className="kb-lib-compare-problem-strip" data-testid="library-compare-problem-strip">
          <span className="kb-lib-compare-problem-label">{S.lib_compare_problem_pages}</span>
          {problemPages.map((pg) => (
            <button
              key={`problem-pg-${pg}`}
              type="button"
              className={`kb-lib-compare-problem-chip${pg === currentPage ? ' is-active' : ''}`}
              data-testid="library-compare-problem-chip"
              onClick={() => setCurrentPage(pg)}
            >
              {`P${pg}`}
            </button>
          ))}
        </div>
      ) : null}

      <div className="kb-lib-compare-split" data-testid="library-quality-compare-split">
        <div className="kb-lib-compare-pane" data-testid="library-compare-markdown-pane">
          <div className="kb-lib-compare-pane-head">
            <span>{`${S.lib_compare_md_pane_title} (<!-- kb_page: ${currentPage} -->)`}</span>
            <span className="kb-lib-compare-pane-meta">
              {S.lib_compare_stats
                .replace('{lines}', String(markdownLineCount))
                .replace('{chars}', String(markdownSlice.length))}
            </span>
          </div>
          <div className="kb-lib-compare-pane-body">
            {loadingInfo ? (
              <div className="kb-lib-compare-empty">
                <Spin size="small" />
              </div>
            ) : markdownSlice ? (
              <pre className="kb-lib-compare-md-pre" data-testid="library-compare-md-text">
                {markdownSlice}
              </pre>
            ) : (
              <div className="kb-lib-compare-empty" data-testid="library-compare-md-empty">
                {S.lib_compare_md_empty}
              </div>
            )}
          </div>
        </div>

        <div className="kb-lib-compare-pane" data-testid="library-compare-pdf-pane">
          <div className="kb-lib-compare-pane-head">
            <span>{S.lib_compare_pdf_pane_title}</span>
            <span className="kb-lib-compare-pane-meta">{pageInfo?.pdf_name || item.name || ''}</span>
          </div>
          <div className="kb-lib-compare-pane-body kb-lib-compare-pdf-body">
            {loadingImage ? (
              <div className="kb-lib-compare-empty">
                <Spin size="small" />
              </div>
            ) : pdfBlobUrl ? (
              <img
                src={pdfBlobUrl}
                alt={`PDF page ${currentPage}`}
                className="kb-lib-compare-pdf-img"
                data-testid="library-compare-pdf-img"
              />
            ) : (
              <div className="kb-lib-compare-empty" data-testid="library-compare-pdf-empty">
                {imageError || S.lib_compare_pdf_unavailable}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}

export function LibraryQualityPageCompareModal({
  open,
  item,
  initialPage,
  repairing = false,
  S,
  onClose,
  onRepairQuality,
}: LibraryQualityPageCompareModalProps) {
  const problemPages = useMemo(() => {
    if (!item) return []
    const targeted = conversionTargetedRepairPages(item)
    if (targeted.length > 0) return targeted
    const sq = item.conversion_quality?.conversion_report?.source_quality
    const rawPages = Array.isArray(sq?.evidence_unreliable_pages) ? sq.evidence_unreliable_pages : []
    return Array.from(
      new Set(
        rawPages
          .map((p) => Number(p))
          .filter((p) => Number.isInteger(p) && p > 0),
      ),
    ).sort((a, b) => a - b)
  }, [item])
  const defaultPage = useMemo(() => {
    if (initialPage && initialPage > 0) return initialPage
    if (problemPages.length > 0) return problemPages[0]
    return 1
  }, [initialPage, problemPages])

  const sourcePath = String(item?.md_path || item?.path || '').trim()
  const paperLabel = item ? stripKnownSourceExt(item.name) : ''

  return (
    <Modal
      open={open}
      onCancel={onClose}
      footer={null}
      width={1240}
      destroyOnClose
      className="kb-lib-compare-modal"
      title={`${S.lib_compare_modal_title}${paperLabel ? ` · ${paperLabel}` : ''}`}
    >
      {open && item && sourcePath ? (
        <LibraryQualityPageCompareBody
          key={`${sourcePath}::${defaultPage}`}
          item={item}
          sourcePath={sourcePath}
          defaultPage={defaultPage}
          problemPages={problemPages}
          repairing={repairing}
          S={S}
          onRepairQuality={onRepairQuality}
        />
      ) : null}
    </Modal>
  )
}
