import { useEffect, useMemo, useState } from 'react'
import { Button, Image, message } from 'antd'
import { EyeOutlined } from '@ant-design/icons'
import { figuresApi, type InspectedCitationFigure, type ResolvedCitationFigure } from '../../api/figures'
import { useT } from '../../i18n'
import { useSettingsStore } from '../../stores/settingsStore'
import { MarkdownRenderer } from './MarkdownRenderer'
import type { CiteDetail } from './citationState'

const FIGURE_SIGNAL_RE = /\bfig(?:ure)?\.?\s*s?\d{1,3}\b|图\s*\d{1,3}/i

function looksEligibleForFigurePreview(detail: CiteDetail): boolean {
  if (detail.isInpaper) return false
  if (!String(detail.sourcePath || '').trim()) return false
  const anchorKind = String(detail.anchorKind || '').trim().toLowerCase()
  const anchorId = String(detail.anchorId || '').trim().toLowerCase()
  if (anchorKind === 'figure' || anchorId.startsWith('fg_')) return true
  const probe = [
    detail.headingPath,
    detail.locationLabel,
    detail.cardLocator,
    String(detail.evidenceQuote || detail.cardEvidence || '').slice(0, 140),
  ].join(' ')
  return FIGURE_SIGNAL_RE.test(probe)
}

export function CitationFigurePreviewPanel({ detail }: { detail: CiteDetail }) {
  const S = useT()
  const uiLocale = useSettingsStore((s) => s.uiLocale)
  const eligible = useMemo(() => looksEligibleForFigurePreview(detail), [detail])
  const [resolved, setResolved] = useState<ResolvedCitationFigure | null>(null)
  const [inspecting, setInspecting] = useState(false)
  const [inspected, setInspected] = useState<InspectedCitationFigure | null>(null)

  const requestKey = useMemo(() => (
    eligible
      ? [
        detail.sourcePath,
        detail.blockId,
        detail.anchorId,
        detail.headingPath,
        String(detail.evidenceQuote || detail.cardEvidence || '').slice(0, 140),
        detail.pageStart,
      ].join('|')
      : ''
  ), [
    detail.anchorId,
    detail.blockId,
    detail.cardEvidence,
    detail.evidenceQuote,
    detail.headingPath,
    detail.pageStart,
    detail.sourcePath,
    eligible,
  ])

  useEffect(() => {
    setResolved(null)
    setInspected(null)
    setInspecting(false)
    if (!eligible || !requestKey) return
    let cancelled = false
    figuresApi.resolve({
      source_path: detail.sourcePath,
      block_id: detail.blockId,
      anchor_id: detail.anchorId,
      heading_path: detail.headingPath || detail.locationLabel,
      evidence_quote: detail.evidenceQuote || detail.cardEvidence,
      page: detail.pageStart,
    }).then((res) => {
      if (!cancelled && res.matched && res.asset_url) {
        setResolved(res)
      }
    })
    return () => {
      cancelled = true
    }
  }, [
    detail.anchorId,
    detail.blockId,
    detail.cardEvidence,
    detail.evidenceQuote,
    detail.headingPath,
    detail.locationLabel,
    detail.pageStart,
    detail.sourcePath,
    eligible,
    requestKey,
  ])

  if (!resolved?.matched || !resolved.asset_url) return null

  const runVisionInspect = async () => {
    if (inspecting) return
    setInspecting(true)
    try {
      const res = await figuresApi.inspect({
        source_path: resolved.source_path || detail.sourcePath,
        figure_num: resolved.figure_num,
        figure_scope: resolved.figure_scope,
        block_id: detail.blockId,
        anchor_id: detail.anchorId,
        heading_path: detail.headingPath,
        evidence_quote: detail.evidenceQuote || detail.cardEvidence,
        question: detail.answerClaim || detail.cardClaim || '',
        locale: uiLocale,
      })
      setInspected(res)
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err || '')
      message.warning(msg || S.cite_figure_inspect_failed)
    } finally {
      setInspecting(false)
    }
  }

  return (
    <div className="kb-cite-figure-panel" data-testid="citation-figure-preview">
      <div className="kb-cite-figure-header">
        <span className="kb-cite-figure-title">
          {S.cite_figure_preview_label}
          {resolved.figure_label ? ` · ${resolved.figure_label}` : ''}
          {resolved.page ? ` (p. ${resolved.page})` : ''}
        </span>
        {resolved.vision_available && !inspected ? (
          <Button
            size="small"
            className="kb-cite-figure-inspect-btn"
            icon={<EyeOutlined />}
            loading={inspecting}
            onClick={() => { void runVisionInspect() }}
            data-testid="citation-figure-inspect-btn"
          >
            {S.cite_figure_inspect_btn}
          </Button>
        ) : null}
      </div>
      <div className="kb-cite-figure-thumb-wrap">
        <Image
          src={resolved.asset_url}
          alt={resolved.figure_label || detail.sourceName}
          className="kb-cite-figure-thumb"
        />
      </div>
      {inspected?.analysis ? (
        <div className="kb-cite-figure-vision-box" data-testid="citation-figure-vision-analysis">
          <div className="kb-cite-figure-vision-badge">
            <span>{S.cite_figure_vision_badge}</span>
            {inspected.model ? <code>{inspected.model}</code> : null}
          </div>
          <div className="kb-cite-figure-vision-body text-xs leading-6">
            <MarkdownRenderer content={inspected.analysis} citeDetails={[]} />
          </div>
        </div>
      ) : null}
    </div>
  )
}
