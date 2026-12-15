import type { LocalEvidenceTable } from '../../api/localEvidenceTurn'
import { groupColumns } from './localTableBinding'

interface Props {
  tables: LocalEvidenceTable[]
  button: (anchor: string, label: string) => React.ReactNode
  S: Record<string, string>
}

function CellText({ text }: { text: string }) {
  // Only simple scripts in the focused view. Keep all other TeX literal,
  // and retain the original text in the full row and the citation.
  const match = /^([^$]*)\$([a-zA-Z0-9]+|\{\})([_^])\{([a-zA-Z0-9+−-]{1,16})\}\$([^$]*)$/.exec(text)
  if (!match) return <>{text}</>
  const [, before, base, kind, script, after] = match
  const Script = kind === '^' ? 'sup' : 'sub'
  return (
    <span role="math" aria-label={text} title={text}>
      {before}{base === '{}' ? '' : base}<Script>{script}</Script>{after}
    </span>
  )
}

function OriginalRow({ row, S }: { row: LocalEvidenceTable; S: Props['S'] }) {
  return (
    <div className="kb-local-table-scroll" role="region" aria-label={S.local_table_scroll} tabIndex={0}>
      <table aria-label={row.column_group ? row.caption : undefined}>
        {!row.column_group && <caption>{row.caption}</caption>}
        <thead><tr>{row.headers.map((name, i) => <th key={i} scope="col">{name}</th>)}</tr></thead>
        <tbody><tr>{row.values.map((value, i) => i
          ? <td key={i}>{value}</td> : <th key={i} scope="row">{value}</th>)}</tr></tbody>
      </table>
    </div>
  )
}

function GroupView({ row, S }: { row: LocalEvidenceTable; S: Props['S'] }) {
  return (
    <div className="kb-local-group" data-testid="local-evidence-group">
      <div className="kb-local-group-label">
        <strong dir="auto">{row.values[0]}</strong>
        <span dir="auto">{row.column_group}</span>
      </div>
      <dl>
        {groupColumns(row).map(i => (
          <div key={i}>
            <dt><CellText text={row.headers[i].split(' / ')[1]} /></dt>
            <dd><CellText text={row.values[i]} /></dd>
          </div>
        ))}
      </dl>
      <p dir="auto">{row.caption}</p>
      <details>
        <summary>{S.local_table_all_columns.replace('{count}', String(row.headers.length))}</summary>
        <OriginalRow row={row} S={S} />
      </details>
    </div>
  )
}

export function LocalEvidenceTables({ tables, button, S }: Props) {
  const grouped = tables.every(t => t.column_group)
  return (
    <details open className="kb-local-review" data-testid="local-evidence-tables">
      <summary><strong>{grouped ? S.local_table_group_title : S.local_table_title}</strong></summary>
      {tables.map(t => (
        <div key={t.anchor} className="kb-local-table">
          {t.column_group ? <GroupView row={t} S={S} /> : <OriginalRow row={t} S={S} />}
          {t.note && <p>{t.note}</p>}
          {t.check_columns && <strong>{S.local_table_columns}</strong>}
          <div className="kb-local-review-links">
            {button(t.anchor, S.local_table_row)}
            {t.prose_anchor ? button(t.prose_anchor, S.local_table_prose)
              : !t.column_group && <span>{S.local_table_no_prose}</span>}
          </div>
        </div>
      ))}
      {!grouped && <p>{S.local_table_hint}</p>}
    </details>
  )
}
