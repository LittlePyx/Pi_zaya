import type { LocalEvidenceTable } from '../../api/localEvidenceTurn'
import type { CiteDetail } from './citationState'

function cells(values: string[]): boolean {
  return Array.isArray(values) && values.length >= 2 && values.length <= 32
    && values.every(value => typeof value === 'string' && value.length <= 1280 && !/[|\r\n]/.test(value))
}

export function groupColumns(table: LocalEvidenceTable): number[] {
  // The leading cell identifies the row. Accept contiguous, complete groups
  // with identical metric order only. Never compute a metric from its peers.
  const group = table.column_group
  if (typeof group !== 'string' || !group || group.length > 80 || table.prose_anchor || table.check_columns) return []
  const groups = new Map<string, string[]>()
  const indices: number[] = []
  let prior = ''
  for (let i = 1; i < table.headers.length; i++) {
    const parts = table.headers[i].split(' / ')
    const [name, metric] = parts
    if (parts.length !== 2 || !name || !metric || (prior !== name && groups.has(name))) return []
    if (!groups.has(name)) groups.set(name, [])
    groups.get(name)!.push(metric)
    if (name === group) indices.push(i)
    prior = name
  }
  const selected = groups.get(group)
  if (!selected || groups.size < 2 || selected.length < 2 || new Set(selected).size !== selected.length) return []
  for (const metrics of groups.values()) {
    if (metrics.length !== selected.length || metrics.some((m, i) => m !== selected[i])) return []
  }
  return indices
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
  if (table.parameter_row !== undefined) {
    return table.parameter_row === true && table.column_group === undefined && !table.prose_anchor
      && table.check_columns && table.headers.length === 2 && !!table.headers[0] && table.headers[1] === ''
      && table.values.every(v => !!v.trim())
  }
  if (table.column_group !== undefined) return groupColumns(table).length > 0
  if (!table.prose_anchor) return true
  const prose = targets.get(table.prose_anchor)?.detail
  return Boolean(prose && row.anchor !== prose.anchor && row.sourcePath === prose.sourcePath
    && row.pageStart === prose.pageStart && prose.pageEnd === row.pageEnd)
}
