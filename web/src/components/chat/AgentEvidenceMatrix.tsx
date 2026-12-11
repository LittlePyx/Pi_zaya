import type { StringMap } from '../../i18n'
import {
  evidenceStatusLabel,
  shortText,
  tx,
  txFmt,
} from './agentTracePanelUtils'

function cleanMatrixPaperLabel(value: unknown): string {
  return String(value || '')
    .trim()
    .replace(/\.(?:en|zh)\.md$/i, '.pdf')
    .replace(/\.md$/i, '.pdf')
}

function cleanMatrixCellValue(value: unknown, limit: number): string {
  const raw = String(value || '')
    .replace(/!\[[^\]]*\]\([^)]*\)/g, ' ')
    .replace(/\[Source\s+passage\s+\d+\s*:[^\]]*\]/gi, ' ')
    .replace(/\s+/g, ' ')
    .trim()
  if (!raw) return ''
  if (/^not identified in (?:the )?retrieved (?:evidence|snippets)\.?$/i.test(raw)) return ''
  if (/^(?:table|tab\.|figure|fig\.|equation|eq\.)\s*[a-z0-9.\-()]+\.?$/i.test(raw)) return ''
  return shortText(raw, limit)
}

export function AgentEvidenceMatrix({
  labels,
  rows,
  subtaskCount,
}: {
  labels: Partial<StringMap>
  rows: Record<string, unknown>[]
  subtaskCount: number
}) {
  if (rows.length <= 0) return null
  const columnLabels = {
    paper: tx(labels, 'agent_trace_col_paper', 'Paper'),
    method: tx(labels, 'agent_trace_col_method', 'Method'),
    result: tx(labels, 'agent_trace_col_result', 'Result'),
    limitation: tx(labels, 'agent_trace_col_limitation', 'Limitation'),
    evidence: tx(labels, 'agent_trace_col_evidence', 'Evidence'),
  }
  return (
    <div className="kb-agent-trace-section kb-agent-matrix" data-testid="agent-evidence-matrix">
      <div className="kb-agent-trace-heading">
        {tx(labels, 'agent_trace_evidence_map', 'Evidence map')}
        {subtaskCount > 0 ? <span>{txFmt(labels, 'agent_trace_subtasks', '{n} subtasks', { n: subtaskCount })}</span> : null}
      </div>
      <div className="kb-agent-matrix-scroll">
        <table>
          <thead>
            <tr>
              <th>{columnLabels.paper}</th>
              <th>{columnLabels.method}</th>
              <th>{columnLabels.result}</th>
              <th>{columnLabels.limitation}</th>
              <th>{columnLabels.evidence}</th>
            </tr>
          </thead>
          <tbody>
            {rows.slice(0, 8).map((row, idx) => {
              const supportStatus = evidenceStatusLabel(row.support_status, labels) || shortText(row.support_status, 40)
              const cleanMethod = cleanMatrixCellValue(row.method, 140)
              const rawResult = cleanMatrixCellValue(row.key_result, 140)
              const cleanResult = rawResult && rawResult !== cleanMethod ? rawResult : ''
              const cleanLimitation = cleanMatrixCellValue(row.limitation, 140)
              const cleanQuote = cleanMatrixCellValue(row.evidence_quote, 160)
              const paperLabel = shortText(
                cleanMatrixPaperLabel(row.paper || row.source_name) || tx(labels, 'agent_trace_source_fallback', 'Source'),
                90,
              )
              return (
                <tr key={`${String(row.source_path || row.source_name || row.paper || 'row')}-${idx}`} data-testid="agent-evidence-matrix-row">
                  <td data-label={columnLabels.paper}>
                    <strong>{paperLabel}</strong>
                    {row.heading_path ? <span>{shortText(row.heading_path, 90)}</span> : null}
                  </td>
                  <td data-label={columnLabels.method}>{cleanMethod || tx(labels, 'agent_trace_not_identified', 'Not identified')}</td>
                  <td data-label={columnLabels.result}>{cleanResult || tx(labels, 'agent_trace_not_identified', 'Not identified')}</td>
                  <td data-label={columnLabels.limitation}>{cleanLimitation || tx(labels, 'agent_trace_not_identified', 'Not identified')}</td>
                  <td data-label={columnLabels.evidence}>
                    <span>{cleanQuote || tx(labels, 'agent_trace_no_quote', 'No quote')}</span>
                    <em>{[row.citation, supportStatus].filter(Boolean).join(' / ')}</em>
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}
