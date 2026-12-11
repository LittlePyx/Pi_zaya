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

export const libraryMetadataApi = {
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
