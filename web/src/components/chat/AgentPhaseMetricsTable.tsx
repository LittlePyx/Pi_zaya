import { phaseNames, type AgentPhaseMetrics } from '../../api/agentPhaseMetrics'
import type { AgentTraceLabels } from './agentTraceTypes'
import { tx, txFmt } from './agentTracePanelUtils'
import './agentPhaseMetrics.css'

export function AgentPhaseMetricsTable({ metrics, labels }: AgentTraceLabels & { metrics?: AgentPhaseMetrics }) {
  if (!metrics) return null
  const missing = tx(labels, 'phase_unknown', 'Unreported')
  const budget = metrics.generation?.thinking_budget
  return (
    <div className="kb-phase-metrics" data-testid="agent-phase-metrics">
      <table>
        <caption>{tx(labels, 'phase_title', 'Turn performance')}</caption>
        <thead>
          <tr>
            <th scope="col">{tx(labels, 'phase_name', 'Stage')}</th>
            <th scope="col">{tx(labels, 'phase_time', 'Time')}</th>
            <th scope="col">{tx(labels, 'phase_calls', 'Calls')}</th>
            <th scope="col">{tx(labels, 'phase_tokens', 'Tokens in / out / total')}</th>
          </tr>
        </thead>
        <tbody>
          {phaseNames.map((name) => {
            const row = metrics[name]
            if (!row) return null
            const full = row.calls === row.usage_calls
            const tokenCounts = [row.input_token_count, row.output_token_count, row.total_token_count]
            return (
              <tr key={name} data-testid={'phase-' + name}>
                <th scope="row">{tx(labels, 'phase_' + name, name)}</th>
                {!row.executed ? (
                  <td colSpan={3}>{tx(labels, 'phase_skipped', 'Not run')}</td>
                ) : (
                  <>
                    <td>{row.elapsed_ms === null ? missing : String(row.elapsed_ms) + ' ms'}</td>
                    <td>
                      {row.calls}
                      {row.failed_calls > 0 && <small>{txFmt(labels, 'phase_failed', '{n} failed', { n: row.failed_calls })}</small>}
                    </td>
                    <td>
                      {row.calls === 0 ? '—'
                        : !full || tokenCounts.every((v) => v === undefined)
                          ? missing : tokenCounts.map((v) => v ?? '—').join(' / ')}
                    </td>
                  </>
                )}
              </tr>
            )
          })}
        </tbody>
      </table>
      {budget != null && <div>{txFmt(labels, 'phase_budget', 'Thinking limit of {n} tokens per request', { n: budget })}</div>}
      <div>{tx(labels, 'phase_detail', 'Token counts come from provider reports. Image time covers separate figure checks.')}</div>
    </div>
  )
}
