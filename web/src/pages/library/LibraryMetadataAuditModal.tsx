import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  Alert,
  Button,
  Empty,
  Input,
  Modal,
  Segmented,
  Space,
  Spin,
  Tag,
  message,
} from 'antd'
import {
  CheckCircleOutlined,
  CloudSyncOutlined,
  ReloadOutlined,
  SaveOutlined,
  ThunderboltOutlined,
} from '@ant-design/icons'
import {
  type BibliographicFields,
  type LibraryMetadataAuditItem,
  type LibraryMetadataAuditSummary,
  libraryMetadataApi,
} from '../../api/libraryMetadata'
import { useSettingsStore } from '../../stores/settingsStore'

interface LibraryMetadataAuditModalProps {
  open: boolean
  onClose: () => void
  onSaved?: () => void
}

const FIELD_LABELS_ZH: Record<keyof BibliographicFields, string> = {
  title: '标题',
  authors: '作者',
  year: '年份',
  venue: '期刊 / 会议',
  doi: 'DOI',
}

const FIELD_LABELS_EN: Record<keyof BibliographicFields, string> = {
  title: 'Title',
  authors: 'Authors',
  year: 'Year',
  venue: 'Venue',
  doi: 'DOI',
}

export function LibraryMetadataAuditModal({
  open,
  onClose,
  onSaved,
}: LibraryMetadataAuditModalProps) {
  const uiLocale = useSettingsStore((s) => s.uiLocale)
  const isZh = String(uiLocale || 'zh').toLowerCase().startsWith('zh')
  const fieldLabels = isZh ? FIELD_LABELS_ZH : FIELD_LABELS_EN

  const [loading, setLoading] = useState(false)
  const [enriching, setEnriching] = useState<'local' | 'crossref' | null>(null)
  const [savingName, setSavingName] = useState('')
  const [error, setError] = useState('')
  const [filterMode, setFilterMode] = useState<'incomplete' | 'all'>('incomplete')
  const [searchQuery, setSearchQuery] = useState('')
  const [summary, setSummary] = useState<LibraryMetadataAuditSummary | null>(null)
  const [items, setItems] = useState<LibraryMetadataAuditItem[]>([])
  const [drafts, setDrafts] = useState<Record<string, BibliographicFields>>({})

  const syncFromAudit = useCallback((nextItems: LibraryMetadataAuditItem[], nextSummary: LibraryMetadataAuditSummary) => {
    setItems(nextItems)
    setSummary(nextSummary)
    const nextDrafts: Record<string, BibliographicFields> = {}
    for (const item of nextItems) {
      nextDrafts[item.pdf_name] = { ...item.current }
    }
    setDrafts(nextDrafts)
  }, [])

  const loadAudit = useCallback(async () => {
    setLoading(true)
    setError('')
    try {
      const res = await libraryMetadataApi.audit()
      syncFromAudit(res.items || [], res.summary)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err || 'Failed to load metadata audit'))
    } finally {
      setLoading(false)
    }
  }, [syncFromAudit])

  useEffect(() => {
    if (!open) return
    void loadAudit()
  }, [loadAudit, open])

  const filteredItems = useMemo(() => {
    const q = searchQuery.trim().toLowerCase()
    return items.filter((item) => {
      if (filterMode === 'incomplete' && item.status === 'complete') return false
      if (!q) return true
      return (
        item.display_name.toLowerCase().includes(q)
        || item.pdf_name.toLowerCase().includes(q)
        || item.current.title.toLowerCase().includes(q)
        || item.current.doi.toLowerCase().includes(q)
      )
    })
  }, [filterMode, items, searchQuery])

  const handleBatchEnrich = async (useCrossref: boolean) => {
    const targetNames = items.filter((item) => item.status === 'incomplete').map((item) => item.pdf_name)
    if (targetNames.length === 0) {
      message.info(isZh ? '当前所有文献题录元数据均已完整' : 'All papers already have complete metadata')
      return
    }
    setEnriching(useCrossref ? 'crossref' : 'local')
    setError('')
    try {
      const res = await libraryMetadataApi.enrich({
        pdf_names: targetNames,
        use_crossref: useCrossref,
        apply: true,
        overwrite: false,
      })
      if (res.audit) {
        syncFromAudit(res.audit.items || [], res.audit.summary)
      }
      message.success(
        isZh
          ? `已自动补全 ${res.updated_count} 篇文献元数据${useCrossref ? `（Crossref 命中 ${res.crossref_hits} 篇）` : ''}`
          : `Updated metadata for ${res.updated_count} paper(s)${useCrossref ? ` (${res.crossref_hits} via Crossref)` : ''}`,
      )
      onSaved?.()
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err || 'Metadata enrichment failed'))
    } finally {
      setEnriching(null)
    }
  }

  const updateDraftField = (pdfName: string, field: keyof BibliographicFields, value: string) => {
    setDrafts((prev) => ({
      ...prev,
      [pdfName]: {
        ...(prev[pdfName] || { title: '', authors: '', year: '', venue: '', doi: '' }),
        [field]: value,
      },
    }))
  }

  const applySuggestedToDraft = (item: LibraryMetadataAuditItem) => {
    setDrafts((prev) => {
      const cur = prev[item.pdf_name] || { ...item.current }
      return {
        ...prev,
        [item.pdf_name]: {
          title: cur.title || item.suggested.title || '',
          authors: cur.authors || item.suggested.authors || '',
          year: cur.year || item.suggested.year || '',
          venue: cur.venue || item.suggested.venue || '',
          doi: cur.doi || item.suggested.doi || '',
        },
      }
    })
  }

  const handleSaveRow = async (item: LibraryMetadataAuditItem) => {
    const draft = drafts[item.pdf_name] || item.current
    setSavingName(item.pdf_name)
    setError('')
    try {
      const res = await libraryMetadataApi.save({
        pdf_name: item.pdf_name,
        ...draft,
      })
      if (res.item) {
        const updatedItem = res.item
        setItems((prev) => prev.map((entry) => (entry.pdf_name === updatedItem.pdf_name ? updatedItem : entry)))
        setDrafts((prev) => ({ ...prev, [updatedItem.pdf_name]: { ...updatedItem.current } }))
      }
      if (res.summary) setSummary(res.summary)
      message.success(isZh ? '题录元数据已保存' : 'Bibliographic metadata saved')
      onSaved?.()
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err || 'Save failed'))
    } finally {
      setSavingName('')
    }
  }

  return (
    <Modal
      open={open}
      onCancel={onClose}
      footer={null}
      width={980}
      destroyOnHidden
      title={(
        <div className="flex flex-wrap items-center gap-2 pr-6">
          <span>{isZh ? '文献题录元数据健康巡检与批量补全' : 'Library Bibliographic Metadata Audit'}</span>
          {summary ? (
            <Space size={4}>
              <Tag color="green" className="!m-0">
                {isZh ? `完整 ${summary.complete}/${summary.total}` : `Complete ${summary.complete}/${summary.total}`}
              </Tag>
              {summary.incomplete > 0 ? (
                <Tag color="orange" className="!m-0">
                  {isZh ? `待补全 ${summary.incomplete}` : `Incomplete ${summary.incomplete}`}
                </Tag>
              ) : null}
            </Space>
          ) : null}
        </div>
      )}
    >
      <div className="space-y-3" data-testid="library-metadata-audit-modal">
        {error ? <Alert type="error" showIcon message={error} /> : null}

        <div className="flex flex-wrap items-center justify-between gap-2">
          <Space size={8} wrap>
            <Segmented
              size="small"
              value={filterMode}
              onChange={(val) => setFilterMode(val as 'incomplete' | 'all')}
              options={[
                {
                  label: isZh
                    ? `仅看缺失 (${summary?.incomplete ?? 0})`
                    : `Incomplete (${summary?.incomplete ?? 0})`,
                  value: 'incomplete',
                },
                {
                  label: isZh
                    ? `全部文献 (${summary?.total ?? 0})`
                    : `All (${summary?.total ?? 0})`,
                  value: 'all',
                },
              ]}
              data-testid="metadata-audit-filter"
            />
            <Input
              size="small"
              allowClear
              style={{ width: 220 }}
              placeholder={isZh ? '搜索文件名 / 标题 / DOI' : 'Filter by filename / title / DOI'}
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              data-testid="metadata-audit-search"
            />
          </Space>

          <Space size={8} wrap>
            <Button
              size="small"
              icon={<ThunderboltOutlined />}
              loading={enriching === 'local'}
              disabled={loading || enriching !== null || (summary?.incomplete ?? 0) === 0}
              onClick={() => { void handleBatchEnrich(false) }}
              data-testid="metadata-audit-enrich-local"
            >
              {isZh ? '本地秒级识别补全' : 'Auto-fill from Local Files'}
            </Button>
            <Button
              type="primary"
              size="small"
              icon={<CloudSyncOutlined />}
              loading={enriching === 'crossref'}
              disabled={loading || enriching !== null || (summary?.incomplete ?? 0) === 0}
              onClick={() => { void handleBatchEnrich(true) }}
              data-testid="metadata-audit-enrich-crossref"
            >
              {isZh ? '联网 Crossref 批量补全' : 'Batch Enrich via Crossref'}
            </Button>
            <Button
              size="small"
              icon={<ReloadOutlined />}
              loading={loading}
              onClick={() => { void loadAudit() }}
              data-testid="metadata-audit-refresh"
            />
          </Space>
        </div>

        {loading && items.length === 0 ? (
          <div className="flex h-48 items-center justify-center">
            <Spin />
          </div>
        ) : filteredItems.length === 0 ? (
          <div className="py-10">
            <Empty
              description={filterMode === 'incomplete'
                ? (isZh ? '当前所有文献的标题、作者、年份、期刊/会议与 DOI 均已齐全。' : 'All papers have complete title, authors, year, venue, and DOI.')
                : (isZh ? '没有匹配的文献记录' : 'No matching papers found')}
            />
          </div>
        ) : (
          <div className="max-h-[62vh] space-y-2.5 overflow-y-auto pr-1">
            {filteredItems.map((item) => {
              const draft = drafts[item.pdf_name] || item.current
              const isSaving = savingName === item.pdf_name
              return (
                <div
                  key={item.pdf_name}
                  className="rounded-xl border border-[var(--border)] bg-[var(--panel)] p-3"
                  data-testid="metadata-audit-row"
                >
                  <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="truncate text-sm font-medium" title={item.display_name}>
                          {item.display_name}
                        </span>
                        {item.status === 'complete' ? (
                          <Tag color="success" icon={<CheckCircleOutlined />} className="!m-0">
                            {isZh ? '已完整' : 'Complete'}
                          </Tag>
                        ) : (
                          item.missing_fields.map((f) => (
                            <Tag key={f} color="warning" className="!m-0">
                              {isZh ? `缺${fieldLabels[f]}` : `No ${fieldLabels[f]}`}
                            </Tag>
                          ))
                        )}
                      </div>
                    </div>

                    <Space size={6}>
                      {item.has_suggestions ? (
                        <Button
                          size="small"
                          onClick={() => applySuggestedToDraft(item)}
                          data-testid="metadata-audit-apply-suggestion"
                        >
                          {isZh ? '填入识别建议' : 'Fill Suggestions'}
                        </Button>
                      ) : null}
                      <Button
                        size="small"
                        type="primary"
                        icon={<SaveOutlined />}
                        loading={isSaving}
                        onClick={() => { void handleSaveRow(item) }}
                        data-testid="metadata-audit-save-row"
                      >
                        {isZh ? '保存' : 'Save'}
                      </Button>
                    </Space>
                  </div>

                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-12">
                    <div className="sm:col-span-6">
                      <div className="mb-0.5 text-[11px] opacity-65">{fieldLabels.title}</div>
                      <Input
                        size="small"
                        value={draft.title}
                        placeholder={item.suggested.title || fieldLabels.title}
                        onChange={(e) => updateDraftField(item.pdf_name, 'title', e.target.value)}
                        data-testid="metadata-input-title"
                      />
                    </div>
                    <div className="sm:col-span-6">
                      <div className="mb-0.5 text-[11px] opacity-65">{fieldLabels.authors}</div>
                      <Input
                        size="small"
                        value={draft.authors}
                        placeholder={item.suggested.authors || fieldLabels.authors}
                        onChange={(e) => updateDraftField(item.pdf_name, 'authors', e.target.value)}
                        data-testid="metadata-input-authors"
                      />
                    </div>
                    <div className="sm:col-span-2">
                      <div className="mb-0.5 text-[11px] opacity-65">{fieldLabels.year}</div>
                      <Input
                        size="small"
                        value={draft.year}
                        placeholder={item.suggested.year || 'YYYY'}
                        onChange={(e) => updateDraftField(item.pdf_name, 'year', e.target.value)}
                        data-testid="metadata-input-year"
                      />
                    </div>
                    <div className="sm:col-span-5">
                      <div className="mb-0.5 text-[11px] opacity-65">{fieldLabels.venue}</div>
                      <Input
                        size="small"
                        value={draft.venue}
                        placeholder={item.suggested.venue || fieldLabels.venue}
                        onChange={(e) => updateDraftField(item.pdf_name, 'venue', e.target.value)}
                        data-testid="metadata-input-venue"
                      />
                    </div>
                    <div className="sm:col-span-5">
                      <div className="mb-0.5 text-[11px] opacity-65">{fieldLabels.doi}</div>
                      <Input
                        size="small"
                        value={draft.doi}
                        placeholder={item.suggested.doi || '10.xxxx/...'}
                        onChange={(e) => updateDraftField(item.pdf_name, 'doi', e.target.value)}
                        data-testid="metadata-input-doi"
                      />
                    </div>
                  </div>
                </div>
              )
            })}
          </div>
        )}
      </div>
    </Modal>
  )
}
