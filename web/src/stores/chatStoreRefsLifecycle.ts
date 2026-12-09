import { useSettingsStore } from './settingsStore'

let refsLoadRequestSequence = 0
const latestRefsLoadRequestByConversation = new Map<string, number>()
const refsLoadControllerByConversation = new Map<string, AbortController>()

export function refsLocalePreferenceKey() {
  const settings = useSettingsStore.getState()
  return `${settings.uiLocale}:${settings.refsCardLocale}:${settings.localePreferencesRevision}`
}

export function invalidateRefsLoadForConversation(convId: string) {
  const key = String(convId || '').trim()
  if (!key) return
  latestRefsLoadRequestByConversation.set(key, ++refsLoadRequestSequence)
  refsLoadControllerByConversation.get(key)?.abort()
  refsLoadControllerByConversation.delete(key)
}

export function beginRefsLoadForConversation(convId: string) {
  const key = String(convId || '').trim()
  const previous = refsLoadControllerByConversation.get(key)
  previous?.abort()
  const controller = new AbortController()
  const requestSequence = ++refsLoadRequestSequence
  latestRefsLoadRequestByConversation.set(key, requestSequence)
  refsLoadControllerByConversation.set(key, controller)
  return { controller, requestSequence, localePreferenceKey: refsLocalePreferenceKey() }
}

export function refsLoadRequestIsCurrent(
  convId: string,
  requestSequence: number,
  localePreferenceKey: string,
  getActiveConvId: () => string | null,
) {
  return latestRefsLoadRequestByConversation.get(convId) === requestSequence
    && refsLocalePreferenceKey() === localePreferenceKey
    && getActiveConvId() === convId
}

export function finishRefsLoadForConversation(convId: string, controller: AbortController) {
  if (refsLoadControllerByConversation.get(convId) === controller) {
    refsLoadControllerByConversation.delete(convId)
  }
}

function latestRefsPack(refs: Record<string, unknown>) {
  const entries = Object.entries(refs || {})
    .map(([key, value]) => ({ key, id: Number(key), value }))
    .filter((entry) => Number.isFinite(entry.id))
    .sort((a, b) => b.id - a.id)
  return entries[0]?.value as {
    hits?: Array<{ ui_meta?: Record<string, unknown>; meta?: Record<string, unknown> }>
    enrichment_pending?: boolean
    payload_mode?: string
    render_status?: string
    display_state?: string
    polish_status?: string
  } | undefined
}

export function needsRefsEnrichment(refs: Record<string, unknown>) {
  // Historical pending packs must not keep a settled conversation polling for
  // five minutes. Only the latest user turn can still change what the user is
  // currently waiting to see.
  const rec = latestRefsPack(refs)
  if (!rec) return false
  if (rec.enrichment_pending === true) return true
  if (rec.enrichment_pending === false) return false
  const renderStatus = String(rec.render_status || '').trim().toLowerCase()
  const displayState = String(rec.display_state || '').trim().toLowerCase()
  const polishStatus = String(rec.polish_status || '').trim().toLowerCase()
  if (
    renderStatus === 'full'
    || renderStatus === 'failed'
    || displayState === 'empty'
    || displayState === 'hidden_by_guide'
    || displayState === 'suppressed'
    || polishStatus === 'full'
  ) {
    return false
  }
  if (rec.enrichment_pending) return true
  const payloadMode = String(rec.payload_mode || '').trim().toLowerCase()
  if (payloadMode === 'fast' || payloadMode === 'pending') return true
  const hits = Array.isArray(rec.hits) ? rec.hits : []
  return hits.some((hit) => (
    String(hit?.meta?.ref_pack_state || '').trim().toLowerCase() === 'pending'
  ))
}

export function refsPayloadRevision(refs: Record<string, unknown>) {
  // Compare the full public response. A narrow projection can miss a later
  // DOI, bibliometrics, SystemB trace, or locate-target upgrade even when the
  // visible summary sentence stays unchanged.
  return JSON.stringify(refs || {})
}
