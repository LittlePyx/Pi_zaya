import { useEffect, useRef, useState } from 'react'
import { Alert, Button, Empty, Space, Spin, Tag } from 'antd'
import { AimOutlined, BulbOutlined, LeftOutlined, RightOutlined, ZoomInOutlined, ZoomOutOutlined } from '@ant-design/icons'
import { figuresApi, type SourcePdfPageInfo } from '../../../api/figures'
import { usePdfEyeCareDarkFilter } from './useReaderKeyboardShortcuts'
import { type ContinuedQuote, quoteOnPage } from './continuedQuote'
import { PdfMatchBadge, PdfPassageHighlight } from './PdfPassageHighlight'
import { useT } from '../../../i18n'

export type ReaderContentViewMode = 'markdown' | 'pdf' | 'split'

interface ReaderInlinePdfPaneProps {
  sourcePath: string
  page: number
  anchorPage?: number
  continuation?: ContinuedQuote
  highlightText?: string
  onPageChange?: (nextPage: number) => void
  compact?: boolean
}

export function ReaderInlinePdfPane({
  sourcePath,
  page,
  anchorPage = 1,
  continuation,
  highlightText = '',
  onPageChange,
  compact = false,
}: ReaderInlinePdfPaneProps) {
  const S = useT()
  const [activePage, setActivePage] = useState(() => Math.max(1, Math.floor(page || 1)))
  const [hdZoom, setHdZoom] = useState(false)
  const [showHighlights, setShowHighlights] = useState(true)
  const [eyeCareDark, toggleEyeCareDark] = usePdfEyeCareDarkFilter()
  const [pageInfo, setPageInfo] = useState<SourcePdfPageInfo | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [blobUrl, setBlobUrl] = useState('')
  const blobCacheRef = useRef<Map<string, string>>(new Map())

  useEffect(() => {
    const incoming = Math.max(1, Math.floor(page || 1))
    setActivePage(incoming)
  }, [page, sourcePath])

  useEffect(() => {
    const cache = blobCacheRef.current
    return () => {
      cache.forEach((url) => URL.revokeObjectURL(url))
      cache.clear()
    }
  }, [sourcePath])

  useEffect(() => {
    if (!sourcePath) return undefined
    let cancelled = false
    const controller = new AbortController()
    const dpi = hdZoom ? 240 : 160
    const highlightQuery = continuation ? quoteOnPage(continuation, activePage)
      : activePage === Math.max(1, Math.floor(anchorPage || 1)) ? String(highlightText || '').trim() : ''

    const run = async () => {
      setLoading(true)
      setError('')
      try {
        const info = await figuresApi.pageInfo({
          source_path: sourcePath,
          page: activePage,
          highlight_text: highlightQuery || undefined,
          include_markdown: false,
        })
        if (cancelled) return
        setPageInfo(info)
        if (!info.available) {
          setBlobUrl('')
          setLoading(false)
          return
        }
        if (info.page !== activePage) {
          setActivePage(info.page)
        }
        const cacheKey = `${info.source_id || sourcePath}::${info.page}::${dpi}`
        const cachedBlob = blobCacheRef.current.get(cacheKey)
        if (cachedBlob) {
          setBlobUrl(cachedBlob)
          setLoading(false)
          return
        }
        const nextBlobUrl = await figuresApi.fetchPageBlobUrl({
          source_path: info.source_id || sourcePath,
          page: info.page,
          dpi,
          signal: controller.signal,
        })
        if (cancelled) {
          URL.revokeObjectURL(nextBlobUrl)
          return
        }
        const cache = blobCacheRef.current
        if (cache.size >= 6) {
          const oldestKey = cache.keys().next().value
          if (oldestKey) {
            const oldUrl = cache.get(oldestKey)
            if (oldUrl) URL.revokeObjectURL(oldUrl)
            cache.delete(oldestKey)
          }
        }
        cache.set(cacheKey, nextBlobUrl)
        setBlobUrl(nextBlobUrl)
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : String(err || 'Failed to load PDF page'))
        }
      } finally {
        if (!cancelled) setLoading(false)
      }
    }

    void run()
    return () => {
      cancelled = true
      controller.abort()
    }
  }, [activePage, anchorPage, continuation, hdZoom, highlightText, sourcePath])

  const totalPages = Math.max(1, Number(pageInfo?.page_count || activePage || 1))
  const visibleInfo = !loading && !error && pageInfo?.page === activePage ? pageInfo : null
  const boxes = visibleInfo?.highlight_boxes || []

  const stepPage = (delta: number) => {
    const next = Math.max(1, Math.min(totalPages, activePage + delta))
    if (next === activePage) return
    setActivePage(next)
    onPageChange?.(next)
  }

  return (
    <div className="kb-reader-inline-pdf-pane" data-testid="reader-inline-pdf-pane">
      <div className="kb-reader-inline-pdf-toolbar">
        <Space size={4} wrap>
          <Button
            size="small"
            icon={<LeftOutlined />}
            disabled={activePage <= 1 || loading}
            onClick={() => stepPage(-1)}
            data-testid="reader-inline-pdf-prev"
          />
          <span className="px-1.5 font-medium tabular-nums" data-testid="reader-inline-pdf-indicator">
            P{activePage} / {totalPages}
          </span>
          <Button
            size="small"
            icon={<RightOutlined />}
            disabled={activePage >= totalPages || loading}
            onClick={() => stepPage(1)}
            data-testid="reader-inline-pdf-next"
          />
        </Space>
        <Space size={4} wrap>
          {(continuation ? quoteOnPage(continuation, activePage)
            : activePage === Math.max(1, Math.floor(anchorPage || 1)) && highlightText.trim()) && (
            <PdfMatchBadge info={visibleInfo} inline continuation={continuation} />
          )}
          {boxes.length > 0 ? (
            <Button
              size="small"
              type={showHighlights ? 'primary' : 'default'}
              ghost={showHighlights}
              icon={<AimOutlined />}
              aria-label={S.reader_pdf_highlight_toggle}
              aria-pressed={showHighlights}
              onClick={() => setShowHighlights((v) => !v)}
              data-testid="reader-inline-pdf-highlight-toggle"
            >
              {compact ? String(boxes.length) : `${S.reader_pdf_highlight_toggle || '定位高亮'} (${boxes.length})`}
            </Button>
          ) : null}
          <Button
            size="small"
            type={eyeCareDark ? 'primary' : 'default'}
            ghost={eyeCareDark}
            icon={<BulbOutlined />}
            onClick={toggleEyeCareDark}
            title={S.reader_pdf_eye_care_title || '切换原 PDF 页深色护眼反色（高亮框不失真）'}
            data-testid="reader-inline-pdf-invert"
          >
            {compact ? '' : (S.reader_pdf_eye_care || '护眼反色')}
          </Button>
          <Button
            size="small"
            icon={hdZoom ? <ZoomOutOutlined /> : <ZoomInOutlined />}
            onClick={() => setHdZoom((v) => !v)}
            data-testid="reader-inline-pdf-zoom"
          >
            {hdZoom ? '240 DPI' : '160 DPI'}
          </Button>
          {pageInfo?.pdf_name && !compact ? (
            <Tag className="!m-0 max-w-[180px] truncate" title={pageInfo.pdf_name}>
              {pageInfo.pdf_name}
            </Tag>
          ) : null}
        </Space>
      </div>

      <div className="kb-reader-inline-pdf-stage">
        {error ? (
          <Alert type="error" showIcon message={error} className="w-full" />
        ) : pageInfo && !pageInfo.available ? (
          <div className="py-12">
            <Empty description={S.reader_inline_pdf_unavailable || '当前文献未关联本地原 PDF 文件'} />
          </div>
        ) : loading ? (
          <div className="flex h-52 w-full items-center justify-center">
            <Spin />
          </div>
        ) : blobUrl ? (
          <div className={`kb-reader-inline-pdf-frame ${hdZoom ? 'is-hd' : ''}`}>
            <img
              src={blobUrl}
              alt={`PDF page ${activePage}`}
              className={`kb-reader-inline-pdf-img ${eyeCareDark ? 'is-dark-inverted' : ''}`}
              data-testid="reader-inline-pdf-image"
            />
            {showHighlights && <PdfPassageHighlight info={visibleInfo} inline />}
          </div>
        ) : null}
      </div>
    </div>
  )
}
