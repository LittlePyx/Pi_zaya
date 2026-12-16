import type { Message } from '../../api/chat'
import type { ReaderOpenPayload } from './reader/readerTypes'

interface Props {
  message: Message
  bodyContent: string
  open?: (payload: ReaderOpenPayload) => void
  S: Record<string, string>
}

function record(value: unknown): value is Record<string, unknown> {
  return Boolean(value && typeof value === 'object' && !Array.isArray(value))
}

function targets({ message, bodyContent }: Props) {
  const meta = message.meta
  const links = meta?.local_equation_locations
  const quality = meta?.answer_quality
  const plan = quality?.citation_plan
  const paths = meta?.canonical_hit_paths
  if (!Array.isArray(links) || !links.length || links.length > 4 || !Array.isArray(paths)
      || meta?.local_evidence_only !== true || !message.refs_user_msg_id
      || meta.refs_user_msg_id !== message.refs_user_msg_id
      || quality?.minimum_ok !== true || quality.has_hits !== true
      || !record(plan) || plan.source !== 'local_evidence_turn' || plan.system_a_enabled !== true
      || plan.system_b_enabled !== false || !Array.isArray(plan.slots) || paths.length !== plan.slots.length) return []

  const seen = new Set<number>()
  const rows: { tag: string; page: number; slot: number; payload: ReaderOpenPayload }[] = []
  const lines = bodyContent.split('\n')
  for (const link of links) {
    const { slot, page, tag, line } = link ?? {}
    const row = plan.slots[slot - 1]
    if (!Number.isSafeInteger(slot) || slot < 1 || seen.has(slot) || !record(row)
        || typeof line !== 'string' || !line.startsWith('- ') || lines.filter(l => l === line).length !== 1
        || !Number.isSafeInteger(page) || page < 1 || row.page_start !== page || row.page_end !== page
        || typeof tag !== 'string' || !/^(?:[A-Z]\.)?[1-9]\d{0,3}[a-z]?$/.test(tag) || row.equation_tag !== tag
        || row.claim_type !== 'formula_location_claim' || row.cite_policy !== 'locate_only' || row.evidence_quote !== ''
        || typeof row.image_sha256 !== 'string' || !/^[a-f0-9]{64}$/.test(row.image_sha256)
        || row.anchor_kind !== 'equation' || typeof row.block_id !== 'string' || !row.block_id
        || typeof row.anchor_id !== 'string' || !row.anchor_id
        || typeof row.source_path !== 'string' || !row.source_path || row.source_path !== paths[slot - 1]
        || !Array.isArray(row.candidate_hits) || row.candidate_hits.length !== 1 || row.candidate_hits[0] !== slot) return []
    seen.add(slot)
    const name = String(row.source_name || row.source_path.split(/[\\/]/).pop() || '').replace(/(?:\.en)?\.md$/i, '')
    const block = { blockId: row.block_id, anchorId: row.anchor_id, anchorKind: 'equation' }
    rows.push({ slot, tag, page, payload: {
      ...block, sourcePath: row.source_path, sourceName: name, strictLocate: true, excerptPage: page,
      locateTarget: { ...block, imageSha256: row.image_sha256, equationTag: tag, hitLevel: 'block',
        claimType: 'formula_location_claim', locatePolicy: 'locate_only' },
    } })
  }
  return rows
}

export function LocalEquationLocations(props: Props) {
  const { open, S } = props
  if (!open) return null
  const rows = targets(props)
  if (!rows.length) return null
  const many = new Set(rows.map(r => r.payload.sourcePath)).size > 1
  return (
    <section className="kb-review-pages kb-local-review-links" data-testid="local-equation-locations"
      aria-label={S.local_equation_locations}>
      {rows.map(({ slot, tag, page, payload }) => (
        <button key={slot} type="button" title={payload.sourceName} data-equation-slot={slot}
          onClick={() => open(payload)}>
          {many && <span dir="auto">{payload.sourceName}</span>}
          {S.local_equation_open.replace('{tag}', tag).replace('{page}', String(page))}
        </button>
      ))}
    </section>
  )
}
