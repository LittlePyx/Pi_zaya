import { api, authFetch, responseError } from './client'

export interface ConnectionProviderStatus {
  has_api_key: boolean
  base_url: string
  model: string
  uses_text_fallback?: boolean
}

export interface SettingsConnectionStatus {
  text: ConnectionProviderStatus
  vision: ConnectionProviderStatus
  web_search?: {
    available: boolean
    enabled: boolean
    has_api_key: boolean
    base_url: string
    model: string
    reason?: 'ready' | 'disabled' | 'missing_api_key' | 'missing_model' | string
  }
  auto_route?: boolean
}

export type LlmReadinessTarget = 'text' | 'vision'
export type LlmReadinessSeverity = 'ok' | 'warning' | 'error'
export type LlmReadinessStatus = 'missing' | 'fallback' | 'configured' | 'ok' | 'failed'

export interface LlmLastTest {
  ok: boolean
  checked_at: number
  error?: string
  error_type?: string
  reply?: string
}

export interface LlmProviderReadiness {
  target: LlmReadinessTarget
  has_api_key: boolean
  base_url: string
  model: string
  uses_text_fallback?: boolean
  status: LlmReadinessStatus
  severity: LlmReadinessSeverity
  reason: string
  last_test?: LlmLastTest | null
}

export interface LlmReadinessPayload {
  providers: Record<LlmReadinessTarget, LlmProviderReadiness>
  overall: {
    status: LlmReadinessSeverity
    reason: string
    target?: LlmReadinessTarget | ''
  }
}

export type AppReadinessSeverity = 'ok' | 'warning' | 'error'

export interface AppReadinessItem {
  key: string
  status: AppReadinessSeverity
  severity: AppReadinessSeverity
  label: string
  detail?: string
  action?: string
}

export interface AppReadinessPayload {
  status: AppReadinessSeverity
  env: string
  production: boolean
  auth_required: boolean
  management_auth_required?: boolean
  items: AppReadinessItem[]
  llm?: LlmReadinessPayload
  restore?: {
    acknowledged?: boolean
    latest?: {
      event?: string
      status?: string
      backup?: string
      created_at?: number
      ok?: boolean
      restart_required?: boolean
      components?: Record<string, boolean>
      errors?: string[]
      warnings?: string[]
    } | null
    acknowledgement?: {
      event?: string
      status?: string
      backup?: string
      created_at?: number
      ok?: boolean
      restart_required?: boolean
      components?: Record<string, boolean>
      errors?: string[]
      warnings?: string[]
    } | null
  }
}

export interface AuthStatusPayload {
  required: boolean
  configured: boolean
  authenticated: boolean
  management_required?: boolean
  management_configured?: boolean
  management_authenticated?: boolean
  env: string
  production: boolean
}

export interface LibraryPathsPayload {
  pdf_dir: string
  md_dir: string
  pdf_source: 'preference' | 'environment' | 'default' | string
  md_source: 'preference' | 'environment' | 'default' | string
  uses_managed_defaults: boolean
}

export interface SettingsPayload {
  model: string
  base_url: string
  has_api_key: boolean
  connection?: SettingsConnectionStatus
  readiness?: LlmReadinessPayload
  app_readiness?: AppReadinessPayload
  db_dir: string
  library_paths?: LibraryPathsPayload
  prefs: Record<string, unknown>
}

export interface SettingsPatch {
  topK?: number
  temperature?: number
  maxTokens?: number
  deepRead?: boolean
  showContext?: boolean
  theme?: 'light' | 'dark'
  pdfDir?: string
  mdDir?: string
  answerContractV1?: boolean
  answerDepthAuto?: boolean
  answerModeHint?: string
  answerOutputMode?: string
  refsCardLocale?: 'auto' | 'zh' | 'en'
  uiLocale?: 'zh' | 'en'
  sidebarCollapsed?: boolean
  textApiKey?: string
  textBaseUrl?: string
  textModel?: string
  visionApiKey?: string
  visionBaseUrl?: string
  visionModel?: string
  webSearchEnabled?: boolean
  webSearchApiKey?: string
  webSearchBaseUrl?: string
  webSearchModel?: string
  autoBackupEnabled?: boolean
  dashscopeRerankEnabled?: boolean
  qualityDataSharingEnabled?: boolean
}

export interface SettingsUpdateResponse {
  ok: boolean
  quality_data_cleanup?: {
    ok: boolean
    removed: number
    error?: string
  }
}

export interface PickDirResponse {
  ok: boolean
  path: string | null
}

export interface LlmTestOverrides {
  apiKey?: string
  baseUrl?: string
  model?: string
}

export type ModelProviderId = 'auto' | 'qwen' | 'deepseek' | 'openai' | 'custom'
export type ModelDiscoveryStatus =
  | 'idle'
  | 'detecting'
  | 'needs_provider'
  | 'needs_base_url'
  | 'unsupported_target'
  | 'discovered'
  | 'fallback'
  | 'manual'
  | 'error'

export interface ModelDiscoveryModel {
  id: string
  label: string
  capabilities: Array<'text' | 'vision' | string>
  source: 'provider' | 'catalog' | string
}

export interface ModelDiscoveryProvider {
  id: Exclude<ModelProviderId, 'auto'>
  label: string
  base_url: string
  targets: Array<'text' | 'vision'>
}

export interface ModelDiscoveryPayload {
  ok: boolean
  status: Exclude<ModelDiscoveryStatus, 'idle' | 'detecting' | 'error'>
  provider: Exclude<ModelProviderId, 'auto'> | ''
  inference: string
  base_url: string
  models: ModelDiscoveryModel[]
  recommended_model: string
  providers: ModelDiscoveryProvider[]
  error?: string
  error_type?: string
}

export interface ModelDiscoveryOverrides {
  provider?: ModelProviderId
  apiKey?: string
  baseUrl?: string
}

function toServerPatch(patch: SettingsPatch) {
  const out: Record<string, unknown> = {}
  if (patch.topK !== undefined) out.top_k = patch.topK
  if (patch.temperature !== undefined) out.temperature = patch.temperature
  if (patch.maxTokens !== undefined) out.max_tokens = patch.maxTokens
  if (patch.deepRead !== undefined) out.deep_read = patch.deepRead
  if (patch.showContext !== undefined) out.show_context = patch.showContext
  if (patch.theme !== undefined) out.theme = patch.theme
  if (patch.pdfDir !== undefined) out.pdf_dir = patch.pdfDir
  if (patch.mdDir !== undefined) out.md_dir = patch.mdDir
  if (patch.answerContractV1 !== undefined) out.answer_contract_v1 = patch.answerContractV1
  if (patch.answerDepthAuto !== undefined) out.answer_depth_auto = patch.answerDepthAuto
  if (patch.answerModeHint !== undefined) out.answer_mode_hint = patch.answerModeHint
  if (patch.answerOutputMode !== undefined) out.answer_output_mode = patch.answerOutputMode
  if (patch.refsCardLocale !== undefined) out.refs_card_locale = patch.refsCardLocale
  if (patch.uiLocale !== undefined) out.ui_locale = patch.uiLocale
  if (patch.sidebarCollapsed !== undefined) out.sidebar_collapsed = patch.sidebarCollapsed
  if (patch.textApiKey !== undefined) out.text_api_key = patch.textApiKey
  if (patch.textBaseUrl !== undefined) out.text_base_url = patch.textBaseUrl
  if (patch.textModel !== undefined) out.text_model = patch.textModel
  if (patch.visionApiKey !== undefined) out.vision_api_key = patch.visionApiKey
  if (patch.visionBaseUrl !== undefined) out.vision_base_url = patch.visionBaseUrl
  if (patch.visionModel !== undefined) out.vision_model = patch.visionModel
  if (patch.webSearchEnabled !== undefined) out.web_search_enabled = patch.webSearchEnabled
  if (patch.webSearchApiKey !== undefined) out.web_search_api_key = patch.webSearchApiKey
  if (patch.webSearchBaseUrl !== undefined) out.web_search_base_url = patch.webSearchBaseUrl
  if (patch.webSearchModel !== undefined) out.web_search_model = patch.webSearchModel
  if (patch.autoBackupEnabled !== undefined) out.auto_backup_enabled = patch.autoBackupEnabled
  if (patch.dashscopeRerankEnabled !== undefined) out.dashscope_rerank_enabled = patch.dashscopeRerankEnabled
  if (patch.qualityDataSharingEnabled !== undefined) out.quality_data_sharing_enabled = patch.qualityDataSharingEnabled
  return out
}

export interface SettingsStorageStatsPayload {
  total_disk_bytes: number
  total_reclaimable_bytes: number
  total_ephemeral_cache_bytes?: number
  databases: Record<string, {
    name: string
    exists: boolean
    total_disk_bytes: number
    reclaimable_bytes: number
    ephemeral_cache_bytes?: number
  }>
}

export interface SettingsStorageCompactPayload {
  ok: boolean
  status: string
  reclaimed_bytes: number
  items: Array<{
    name: string
    status: string
    before_bytes: number
    after_bytes: number
    reclaimed_bytes: number
    pruned_render_cache?: {
      cleared_message_refs: number
      pruned_message_metas: number
    }
  }>
}

export interface RetrievalTerms {
  revision: string
  groups: string[][]
}

export const settingsApi = {
  retrievalTerms: () => api.get<RetrievalTerms>('/api/settings/retrieval-terms'),
  saveRetrievalTerms: (body: RetrievalTerms) => api.patch<RetrievalTerms>('/api/settings/retrieval-terms', body),
  get: () => api.get<SettingsPayload>('/api/settings'),
  update: (patch: SettingsPatch) =>
    api.patch<SettingsUpdateResponse>('/api/settings', toServerPatch(patch)),
  pickDir: (target: 'pdf' | 'md', initialDir?: string) =>
    api.post<PickDirResponse>('/api/settings/pick-dir', {
      target,
      initial_dir: initialDir || '',
    }),
  testLlm: (target: 'text' | 'vision' = 'text', overrides: LlmTestOverrides = {}, signal?: AbortSignal) =>
    api.post<{ ok: boolean; reply?: string; error?: string; error_type?: string; checked_at?: number }>('/api/settings/test-llm', {
      target,
      api_key: overrides.apiKey || undefined,
      base_url: overrides.baseUrl || undefined,
      model: overrides.model || undefined,
    }, { signal }),
  discoverModels: (
    target: 'text' | 'vision',
    overrides: ModelDiscoveryOverrides = {},
    signal?: AbortSignal,
  ) => api.post<ModelDiscoveryPayload>('/api/settings/discover-models', {
    target,
    provider: overrides.provider || 'auto',
    api_key: overrides.apiKey || undefined,
    base_url: overrides.baseUrl || undefined,
  }, { signal }),
  readiness: () => api.get<LlmReadinessPayload>('/api/settings/readiness'),
  appReadiness: () => api.get<AppReadinessPayload>('/api/readiness'),
  health: () => api.get<{ status: string; env?: string; production?: boolean; auth?: { required: boolean; configured: boolean } }>('/api/health'),
  authStatus: () => api.get<AuthStatusPayload>('/api/auth/status'),
  authLogin: (token: string) => api.post<{ ok: boolean } & AuthStatusPayload>('/api/auth/login', { token }),
  authLogout: () => api.post<{ ok: boolean }>('/api/auth/logout'),
  storageStats: () => api.get<SettingsStorageStatsPayload>('/api/settings/storage-stats'),
  compactStorage: (pruneRenderCache = true) =>
    api.post<SettingsStorageCompactPayload>('/api/settings/storage-compact', {
      prune_render_cache: pruneRenderCache,
      dry_run: false,
    }),
  exportWorkspaceBackup: async () => {
    const res = await authFetch('/api/settings/workspace-backup', { method: 'GET' })
    if (!res.ok) {
      throw await responseError(res)
    }
    const blob = await res.blob()
    const disp = String(res.headers.get('content-disposition') || '')
    const match = disp.match(/filename="?([^";]+)"?/i)
    const filename = match?.[1] || 'Pi_zaya-workspace-backup.zip'
    const href = URL.createObjectURL(blob)
    try {
      const a = document.createElement('a')
      a.href = href
      a.download = filename
      document.body.appendChild(a)
      a.click()
      a.remove()
    } finally {
      window.setTimeout(() => URL.revokeObjectURL(href), 2000)
    }
    return { filename }
  },
}
