import { api } from './client'

export interface UnitConversionHint {
  raw: string
  canonical: string
  dimension: 'time' | 'frequency' | 'frame_rate' | 'length' | 'storage' | 'ratio' | string
}

export interface ResearchBriefStanceSourceRef {
  citation_number: number
  source_pdf: string
  source_path: string
  page_start?: number | null
  heading_path?: string
  evidence_index: number
}

export interface ResearchBriefStanceItem {
  text: string
  citation_numbers: number[]
  sources: ResearchBriefStanceSourceRef[]
  origin: 'matrix_audit' | 'brief_claim' | string
  metric?: string
  boundaries?: string[]
}

export interface ResearchBriefStanceSummary {
  consensus: ResearchBriefStanceItem[]
  conditional_differences: ResearchBriefStanceItem[]
  direct_divergences: ResearchBriefStanceItem[]
  total_grouped: number
}

export interface PaperBacklinkAnchor {
  field?: string
  page_start?: number | null
  heading_path?: string
  block_id?: string
  anchor_id?: string
  snippet?: string
}

export interface PaperNoteBacklink {
  note_id: string
  project_id?: string | null
  title: string
  tags: string[]
  pages: number[]
  anchors: PaperBacklinkAnchor[]
  updated_at?: number
}

export interface PaperMatrixBacklink {
  matrix_id: string
  project_id: string
  project_name?: string
  title: string
  quality_status: string
  pages: number[]
  anchors: PaperBacklinkAnchor[]
  updated_at?: number
}

export interface PaperBacklinksResponse {
  source_path: string
  source_pdf: string
  total_count: number
  notes: PaperNoteBacklink[]
  matrices: PaperMatrixBacklink[]
}

const QUANTITY_RE = /(?<![A-Za-z0-9_])([-+]?)(\d+(?:\.\d+)?|\.\d+)\s*(ns|μs|µs|us|ms|sec|seconds?|s|min|MHz|kHz|Hz|fps|frames\/s|mm|cm|nm|μm|µm|um|TB|GB|KB)(?![A-Za-z0-9_/])/gi
const RATIO_RE = /(?:sampling\s+(?:rate|ratio)|sub[- ]?sampling\s+ratio|采样率|压缩率)\s*(?:=|:|of|at|为|是)?\s*(0\.\d+)(?!\s*%)/gi

function fmtNum(val: number): string {
  const abs = Math.abs(val)
  let out = abs >= 10
    ? val.toFixed(2)
    : abs >= 1
      ? val.toFixed(3)
      : abs >= 0.001
        ? val.toFixed(4)
        : val.toPrecision(3)
  if (out.includes('.') && !/e/i.test(out)) {
    out = out.replace(/0+$/, '').replace(/\.$/, '')
  }
  return out
}

export function extractClientUnitConversions(text: unknown, limit = 4): UnitConversionHint[] {
  const surface = String(text || '').trim()
  if (!surface) return []
  const results: UnitConversionHint[] = []
  const seen = new Set<string>()
  QUANTITY_RE.lastIndex = 0
  let match: RegExpExecArray | null
  while ((match = QUANTITY_RE.exec(surface)) !== null) {
    const raw = match[0].trim()
    const value = Number(`${match[1] || ''}${match[2]}`)
    if (!Number.isFinite(value)) continue
    const u = match[3].toLowerCase()
    let canonical = ''
    let dimension = ''
    if (u === 's' || u === 'sec' || u === 'second' || u === 'seconds') {
      if (value <= 0 || value > 3600) continue
      canonical = `${fmtNum(value * 1000)} ms`
      dimension = 'time'
    } else if (u === 'μs' || u === 'µs' || u === 'us') {
      canonical = `${fmtNum(value / 1000)} ms`
      dimension = 'time'
    } else if (u === 'ns') {
      canonical = `${fmtNum(value / 1_000_000)} ms`
      dimension = 'time'
    } else if (u === 'min') {
      if (value <= 0 || value > 600) continue
      canonical = `${fmtNum(value * 60_000)} ms`
      dimension = 'time'
    } else if (u === 'khz') {
      const hz = value * 1000
      canonical = hz > 0 ? `${fmtNum(hz)} Hz (${fmtNum(1000 / hz)} ms)` : `${fmtNum(hz)} Hz`
      dimension = 'frequency'
    } else if (u === 'mhz') {
      canonical = `${fmtNum(value * 1_000_000)} Hz`
      dimension = 'frequency'
    } else if (u === 'fps' || u === 'frames/s') {
      if (value > 0) {
        canonical = `${fmtNum(value)} Hz (${fmtNum(1000 / value)} ms/frame)`
        dimension = 'frame_rate'
      }
    } else if (u === 'hz') {
      if (value > 0) {
        canonical = `${fmtNum(1000 / value)} ms/cycle`
        dimension = 'frequency'
      }
    } else if (u === 'nm') {
      canonical = `${fmtNum(value / 1000)} μm`
      dimension = 'length'
    } else if (u === 'mm') {
      canonical = `${fmtNum(value * 1000)} μm`
      dimension = 'length'
    } else if (u === 'cm') {
      canonical = `${fmtNum(value * 10_000)} μm`
      dimension = 'length'
    } else if (u === 'um') {
      canonical = `${fmtNum(value)} μm`
      dimension = 'length'
    } else if (u === 'gb') {
      canonical = `${fmtNum(value * 1024)} MB`
      dimension = 'storage'
    } else if (u === 'tb') {
      canonical = `${fmtNum(value * 1024 * 1024)} MB`
      dimension = 'storage'
    } else if (u === 'kb') {
      canonical = `${fmtNum(value / 1024)} MB`
      dimension = 'storage'
    }
    const key = raw.toLowerCase()
    if (canonical && !seen.has(key)) {
      seen.add(key)
      results.push({ raw, canonical, dimension })
      if (results.length >= limit) return results
    }
  }
  RATIO_RE.lastIndex = 0
  while ((match = RATIO_RE.exec(surface)) !== null) {
    const rawNum = match[1]
    const ratio = Number(rawNum)
    if (ratio > 0 && ratio < 1 && !seen.has(rawNum)) {
      seen.add(rawNum)
      results.push({ raw: rawNum, canonical: `${fmtNum(ratio * 100)}%`, dimension: 'ratio' })
      if (results.length >= limit) break
    }
  }
  return results
}

export async function fetchPaperBacklinks(sourcePath: string): Promise<PaperBacklinksResponse> {
  const clean = String(sourcePath || '').trim()
  if (!clean) {
    return { source_path: '', source_pdf: '', total_count: 0, notes: [], matrices: [] }
  }
  return api.get<PaperBacklinksResponse>(
    `/api/references/reader/backlinks?source_path=${encodeURIComponent(clean)}`,
  )
}
