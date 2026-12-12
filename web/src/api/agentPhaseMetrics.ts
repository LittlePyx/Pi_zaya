import type { AgentTracePlanStep, AgentTraceExecutionStep, AgentTraceVerification, ResearchRun, AgentTraceSummary } from './chat'

export const phaseNames = ['retrieval', 'rerank', 'visual', 'generation'] as const
type PhaseName = (typeof phaseNames)[number]

export type PhaseMetric = {
  executed: boolean
  elapsed_ms: number | null
  calls: number
  failed_calls: number
  usage_calls: number
  input_token_count?: number
  output_token_count?: number
  total_token_count?: number
  thinking_budget?: number
}
export type AgentPhaseMetrics = Partial<Record<PhaseName, PhaseMetric>>

function count(value: unknown) {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? value : undefined
}

export function readPhaseMetrics(value: unknown): AgentPhaseMetrics | undefined {
  if (!value || typeof value !== 'object') return
  const rows: AgentPhaseMetrics = {}
  for (const key of phaseNames) {
    const raw = (value as Record<string, unknown>)[key]
    if (!raw || typeof raw !== 'object') continue
    const row = raw as Record<string, unknown>
    if (typeof row.executed !== 'boolean') continue
    const elapsed = row.elapsed_ms
    rows[key] = {
      executed: row.executed,
      elapsed_ms: typeof elapsed === 'number' && Number.isFinite(elapsed) && elapsed >= 0 ? elapsed : null,
      calls: count(row.calls) ?? 0,
      failed_calls: count(row.failed_calls) ?? 0,
      usage_calls: count(row.usage_calls) ?? 0,
      input_token_count: count(row.input_token_count),
      output_token_count: count(row.output_token_count),
      total_token_count: count(row.total_token_count),
      thinking_budget: count(row.thinking_budget),
    }
  }
  return Object.keys(rows).length ? rows : undefined
}

export interface AgentTrace {
  mode?: 'research_agent' | string
  phase_metrics?: AgentPhaseMetrics
  question_type?: string
  context?: Record<string, unknown>
  plan?: AgentTracePlanStep[]
  steps?: AgentTraceExecutionStep[]
  verification?: AgentTraceVerification
  research_run?: ResearchRun | Record<string, unknown>
  summary?: AgentTraceSummary | Record<string, unknown>
  status?: string
  errors?: string[]
  [key: string]: unknown
}
