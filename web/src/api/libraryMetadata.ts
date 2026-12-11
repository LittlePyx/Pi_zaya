import { api } from './client'

export type BibliographicFieldKey = 'title' | 'authors' | 'year' | 'venue' | 'doi'

export interface BibliographicFields {
  title: string
  authors: string
  year: string
  venue: string
  doi: string
}

export interface LibraryMetadataAuditItem {
  pdf_name: string
  display_name: string
  sha1: string
  md_exists: boolean
  status: 'complete' | 'incomplete'
  missing_fields: BibliographicFieldKey[]
  current: BibliographicFields
  suggested: Partial<BibliographicFields>
  has_suggestions: boolean
}

export interface LibraryMetadataAuditSummary {
  total: number
  complete: number
  incomplete: number
  missing_counts: Record<BibliographicFieldKey, number>
}

export interface LibraryMetadataAuditResponse {
  ok: boolean
  summary: LibraryMetadataAuditSummary
  items: LibraryMetadataAuditItem[]
}

export interface LibraryMetadataEnrichResponse {
  ok: boolean
  applied: boolean
  updated_count: number
  crossref_hits: number
  results: Array<{
    pdf_name: string
    changed: boolean
    changed_fields: BibliographicFieldKey[]
    proposed: BibliographicFields
    missing_after: BibliographicFieldKey[]
  }>
  audit: LibraryMetadataAuditResponse
}

export interface LibraryMetadataSaveResponse {
  ok: boolean
  item: LibraryMetadataAuditItem | null
  summary: LibraryMetadataAuditSummary
}

export interface LibraryCitationGraphNode {
  id: string
  pdf_name: string
  display_name: string
  title: string
  venue: string
  year: string
  doi: string
  md_exists: boolean
  in_degree: number
  out_degree: number
}

export interface LibraryCitationGraphEdge {
  citing_pdf: string
  citing_display_name: string
  citing_title: string
  citing_year: string
  citing_venue: string
  cited_pdf: string
  cited_display_name: string
  cited_title: string
  cited_year: string
  cited_venue: string
  ref_num: number
  match_method: string
  citing_page: number
  citing_heading: string
  citing_snippet: string
}

export interface LibraryCitationGraphResponse {
  ok: boolean
  summary: {
    total_papers: number
    connected_papers: number
    edge_count: number
  }
  nodes: LibraryCitationGraphNode[]
  edges: LibraryCitationGraphEdge[]
}

export const libraryMetadataApi = {
  citationGraph: () => api.get<LibraryCitationGraphResponse>('/api/library/metadata/citation-graph'),
  audit: () => api.get<LibraryMetadataAuditResponse>('/api/library/metadata/audit'),
  enrich: (body: {
    pdf_names?: string[]
    use_crossref?: boolean
    apply?: boolean
    overwrite?: boolean
  }) => api.post<LibraryMetadataEnrichResponse>('/api/library/metadata/enrich', body),
  save: (body: {
    pdf_name: string
    title?: string
    authors?: string
    year?: string
    venue?: string
    doi?: string
  }) => api.post<LibraryMetadataSaveResponse>('/api/library/metadata/save', body),
}
