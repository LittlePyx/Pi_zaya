import type { LocalEvidenceTable } from '../../api/localEvidenceTurn'
import type { CiteDetail } from './citationState'

function cells(values: string[]): boolean {
  return Array.isArray(values) && values.length >= 2 && values.length <= 32
    && values.every(value => typeof value === 'string' && value.length <= 1280)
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
  if (normalize(literal) !== normalize('|' + table.values.join('|') + '|')) return false
  if (!table.prose_anchor) return true
  const prose = targets.get(table.prose_anchor)?.detail
  return Boolean(prose && row.anchor !== prose.anchor && row.sourcePath === prose.sourcePath
    && row.pageStart === prose.pageStart && prose.pageEnd === row.pageEnd)
}

interface Props {
  tables: LocalEvidenceTable[]
  button: (anchor: string, label: string) => React.ReactNode
  S: Record<string, string>
}

export function LocalEvidenceTables({ tables, button, S }: Props) {
  return (
    <details open className="kb-local-review" data-testid="local-evidence-tables">
      <summary><strong>{S.local_table_title}</strong></summary>
      {tables.map(t => (
        <div key={t.anchor} className="kb-local-table">
          <div className="kb-local-table-scroll" role="region" aria-label={S.local_table_scroll} tabIndex={0}>
            <table>
              <caption>{t.caption}</caption>
              <thead><tr>{t.headers.map((name, i) => <th key={i} scope="col">{name}</th>)}</tr></thead>
              <tbody><tr>{t.values.map((value, i) => i
                ? <td key={i}>{value}</td> : <th key={i} scope="row">{value}</th>)}</tr></tbody>
            </table>
          </div>
          {t.note && <p>{t.note}</p>}
          {t.check_columns && <strong>{S.local_table_columns}</strong>}
          <div className="kb-local-review-links">
            {button(t.anchor, S.local_table_row)}
            {t.prose_anchor ? button(t.prose_anchor, S.local_table_prose) : <span>{S.local_table_no_prose}</span>}
          </div>
        </div>
      ))}
      <p>{S.local_table_hint}</p>
    </details>
  )
}
