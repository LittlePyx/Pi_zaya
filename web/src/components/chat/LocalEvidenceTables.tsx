import type { LocalEvidenceTable } from '../../api/localEvidenceTurn'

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
