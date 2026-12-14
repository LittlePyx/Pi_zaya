import { api, authFetch, responseError } from './client'

export interface PdfPageHighlightBox {
  x: number
  y: number
  w: number
  h: number
}

export interface PdfPageSubpanel {
  label: string
  description?: string
  box: PdfPageHighlightBox
}

export interface SourcePdfPageInfo {
  available: boolean
  page: number
  page_count: number
  pdf_name: string
  source_id?: string
  image_url: string
  highlight_matched?: boolean
  highlight_match_kind?: 'passage' | 'partial' | 'ambiguous' | 'none'
  highlight_boxes?: PdfPageHighlightBox[]
  subpanels?: PdfPageSubpanel[]
  markdown_page_text?: string
}

export interface ResolvedCitationFigure {
  matched: boolean
  figure_num?: number
  figure_scope?: string
  figure_label?: string
  page?: number
  caption?: string
  asset_url?: string
  source_path?: string
  source_name?: string
  vision_available?: boolean
}

export interface InspectedCitationFigure extends ResolvedCitationFigure {
  analysis: string
  model: string
}

const resolveCache = new Map<string, Promise<ResolvedCitationFigure>>()
const inspectCache = new Map<string, Promise<InspectedCitationFigure>>()

export const figuresApi = {
  resolve(params: {
    source_path: string
    block_id?: string
    anchor_id?: string
    heading_path?: string
    evidence_quote?: string
    page?: number
  }): Promise<ResolvedCitationFigure> {
    const q = new URLSearchParams()
    q.set('source_path', params.source_path)
    if (params.block_id) q.set('block_id', params.block_id)
    if (params.anchor_id) q.set('anchor_id', params.anchor_id)
    if (params.heading_path) q.set('heading_path', params.heading_path.slice(0, 500))
    if (params.evidence_quote) q.set('evidence_quote', params.evidence_quote.slice(0, 600))
    if (params.page && params.page > 0) q.set('page', String(params.page))
    const key = q.toString()
    const hit = resolveCache.get(key)
    if (hit) return hit
    const req = api.get<ResolvedCitationFigure>(`/api/figures/resolve?${key}`).catch(() => ({ matched: false }))
    resolveCache.set(key, req)
    if (resolveCache.size > 160) {
      const firstKey = resolveCache.keys().next().value
      if (firstKey) resolveCache.delete(firstKey)
    }
    return req
  },

  inspect(body: {
    source_path: string
    figure_num?: number
    figure_scope?: string
    block_id?: string
    anchor_id?: string
    heading_path?: string
    evidence_quote?: string
    question?: string
    locale?: string
  }): Promise<InspectedCitationFigure> {
    const key = JSON.stringify([
      body.source_path,
      body.figure_num || 0,
      body.figure_scope || '',
      body.block_id || '',
      body.locale || '',
      body.question || '',
    ])
    const hit = inspectCache.get(key)
    if (hit) return hit
    const req = api.post<InspectedCitationFigure>('/api/figures/inspect', body).catch((err) => {
      inspectCache.delete(key)
      throw err
    })
    inspectCache.set(key, req)
    return req
  },

  pageInfo(params: {
    source_path: string
    page?: number
    highlight_text?: string
    include_markdown?: boolean
  }): Promise<SourcePdfPageInfo> {
    const q = new URLSearchParams()
    q.set('source_path', params.source_path)
    q.set('page', String(Math.max(1, Math.floor(params.page || 1))))
    const original = params.highlight_text?.trim() || ''
    const query = original.slice(0, 1400)
    if (query) q.set('highlight_text', query)
    if (params.include_markdown) {
      q.set('include_markdown', 'true')
    }
    return api.get<SourcePdfPageInfo>(`/api/figures/page-info?${q.toString()}`).then((info) => {
      // A match of a truncated request only locates part of the selected text.
      if (info.highlight_match_kind === 'passage' && original !== query) {
        return { ...info, highlight_match_kind: 'partial' as const }
      }
      return info
    }).catch(() => ({
      available: false,
      page: Math.max(1, Math.floor(params.page || 1)),
      page_count: 0,
      pdf_name: '',
      image_url: '',
      highlight_matched: false,
      highlight_boxes: [],
    }))
  },

  async fetchPageBlobUrl(params: { source_path: string; page: number; dpi?: number; signal?: AbortSignal }): Promise<string> {
    const q = new URLSearchParams()
    q.set('source_path', params.source_path)
    q.set('page', String(Math.max(1, Math.floor(params.page || 1))))
    q.set('dpi', String(Math.max(96, Math.min(280, Math.floor(params.dpi || 160)))))
    const resp = await authFetch(`/api/figures/page-render?${q.toString()}`, { signal: params.signal })
    if (!resp.ok) {
      throw await responseError(resp)
    }
    const blob = await resp.blob()
    return URL.createObjectURL(blob)
  },
}
