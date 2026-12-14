import type { LocalEvidenceTable } from '../../api/localEvidenceTurn'
import type { CiteDetail } from './citationState'

function cells(values: string[]): boolean {
  return Array.isArray(values) && values.length >= 2 && values.length <= 32
    && values.every(value => typeof value === 'string' && value.length <= 1280 && !/[|\r\n]/.test(value))
}

export function validTable(
  table: LocalEvidenceTable,
  targets: Map<string, { detail: CiteDetail }>,
) {
  if (!table || !cells(table.headers) || !cells(table.values) || table.headers.length !== table.values.length
      || typeof table.caption !== 'string' || !table.caption || table.caption.length > 840
      || typeof table.note !== 'string' || table.note.length > 840
      || typeof table.check_columns !== 'boolean' || typeof table.prose_anchor !== 'string') return false
  const row = targets.get(table.anchor)?.detail
  if (!row || !(row.pageStart > 0) || row.pageStart !== row.pageEnd) return false
  const literal = row.readerEvidenceQuote || row.evidenceQuote
  // Do not let a stale table change a number or drop a column from the bound row.
  const normalize = (s: string) => s.trim().replace(/\s*\|\s*/g, '|')
  if (!literal || normalize(literal) !== normalize('|' + table.values.join('|') + '|')) return false
  if (!table.prose_anchor) return true
  const prose = targets.get(table.prose_anchor)?.detail
  return Boolean(prose && row.anchor !== prose.anchor && row.sourcePath === prose.sourcePath
    && row.pageStart === prose.pageStart && prose.pageEnd === row.pageEnd)
}
