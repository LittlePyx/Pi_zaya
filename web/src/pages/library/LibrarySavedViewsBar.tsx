import { useState } from 'react'
import { Button, Input, Space, Tag } from 'antd'
import { BookOutlined, CheckOutlined, CloseOutlined, PlusOutlined } from '@ant-design/icons'
import type { ReadingStatusValue } from './useLibraryFileFilters'
import { useSettingsStore } from '../../stores/settingsStore'

export interface LibrarySavedFilterView {
  id: string
  name: string
  fileKeyword: string
  paperCategoryFilter: string
  paperTagFilter: string
  readingStatusFilter: ReadingStatusValue
  onlyUnread: boolean
  onlyUnclassified: boolean
  onlySuggested: boolean
  createdAt: number
}

const STORAGE_KEY = 'kb:library-saved-views:v1'
const MAX_SAVED_VIEWS = 16

function loadSavedViews(): LibrarySavedFilterView[] {
  if (typeof window === 'undefined') return []
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw)
    if (!Array.isArray(parsed)) return []
    return parsed
      .filter((item): item is LibrarySavedFilterView => Boolean(
        item && typeof item === 'object' && typeof item.id === 'string' && typeof item.name === 'string',
      ))
      .slice(0, MAX_SAVED_VIEWS)
  } catch {
    return []
  }
}

function persistSavedViews(views: LibrarySavedFilterView[]): void {
  if (typeof window === 'undefined') return
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(views.slice(0, MAX_SAVED_VIEWS)))
  } catch {
    // ignore quota errors
  }
}

interface LibrarySavedViewsBarProps {
  fileKeyword: string
  paperCategoryFilter: string
  paperTagFilter: string
  readingStatusFilter: ReadingStatusValue
  onlyUnread: boolean
  onlyUnclassified: boolean
  onlySuggested: boolean
  onApplyView: (view: LibrarySavedFilterView) => void
}

export function LibrarySavedViewsBar({
  fileKeyword,
  paperCategoryFilter,
  paperTagFilter,
  readingStatusFilter,
  onlyUnread,
  onlyUnclassified,
  onlySuggested,
  onApplyView,
}: LibrarySavedViewsBarProps) {
  const uiLocale = useSettingsStore((s) => s.uiLocale)
  const isZh = String(uiLocale || 'zh').toLowerCase().startsWith('zh')

  const [views, setViews] = useState<LibrarySavedFilterView[]>(() => loadSavedViews())
  const [naming, setNaming] = useState(false)
  const [draftName, setDraftName] = useState('')

  const hasActiveFilter = Boolean(
    fileKeyword.trim()
    || paperCategoryFilter
    || paperTagFilter
    || readingStatusFilter
    || onlyUnread
    || onlyUnclassified
    || onlySuggested,
  )

  const defaultSuggestedName = () => {
    const parts = [
      paperCategoryFilter,
      paperTagFilter ? `#${paperTagFilter}` : '',
      readingStatusFilter,
      onlyUnread ? (isZh ? '仅未读' : 'Unread') : '',
      onlyUnclassified ? (isZh ? '未分类' : 'Unclassified') : '',
      onlySuggested ? (isZh ? '有建议' : 'Suggested') : '',
      fileKeyword.trim(),
    ].filter(Boolean)
    return parts.join(' · ').slice(0, 36) || (isZh ? '自定义视图' : 'Saved View')
  }

  const startNaming = () => {
    setDraftName(defaultSuggestedName())
    setNaming(true)
  }

  const confirmSave = () => {
    const cleanName = draftName.trim() || defaultSuggestedName()
    const nextItem: LibrarySavedFilterView = {
      id: `sv-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      name: cleanName,
      fileKeyword: fileKeyword.trim(),
      paperCategoryFilter,
      paperTagFilter,
      readingStatusFilter,
      onlyUnread,
      onlyUnclassified,
      onlySuggested,
      createdAt: Date.now(),
    }
    const next = [...views.filter((v) => v.name !== cleanName), nextItem].slice(-MAX_SAVED_VIEWS)
    persistSavedViews(next)
    setViews(next)
    setNaming(false)
    setDraftName('')
  }

  const deleteView = (id: string) => {
    const next = views.filter((v) => v.id !== id)
    persistSavedViews(next)
    setViews(next)
  }

  const isViewMatchingCurrent = (v: LibrarySavedFilterView) => (
    v.fileKeyword === fileKeyword.trim()
    && v.paperCategoryFilter === paperCategoryFilter
    && v.paperTagFilter === paperTagFilter
    && v.readingStatusFilter === readingStatusFilter
    && v.onlyUnread === onlyUnread
    && v.onlyUnclassified === onlyUnclassified
    && v.onlySuggested === onlySuggested
  )

  if (views.length === 0 && !hasActiveFilter) return null

  return (
    <div
      className="flex flex-wrap items-center gap-2 rounded-xl border border-[var(--border)] bg-[var(--panel)] px-3 py-2 text-xs"
      data-testid="library-saved-views-bar"
    >
      <span className="inline-flex items-center gap-1 font-medium opacity-70">
        <BookOutlined />
        <span>{isZh ? '快捷视图：' : 'Saved Views:'}</span>
      </span>

      <Space size={6} wrap>
        {views.map((view) => {
          const active = isViewMatchingCurrent(view)
          return (
            <Tag
              key={view.id}
              color={active ? 'blue' : undefined}
              closable
              onClose={(e) => {
                e.preventDefault()
                e.stopPropagation()
                deleteView(view.id)
              }}
              onClick={() => onApplyView(view)}
              className="!m-0 cursor-pointer select-none px-2.5 py-0.5 text-xs"
              data-testid="library-saved-view-chip"
            >
              {view.name}
            </Tag>
          )
        })}

        {hasActiveFilter && !naming ? (
          <Button
            size="small"
            type="dashed"
            icon={<PlusOutlined />}
            onClick={startNaming}
            data-testid="library-save-current-view"
          >
            {isZh ? '保存当前筛选视图' : 'Save Current View'}
          </Button>
        ) : null}

        {naming ? (
          <Space size={4}>
            <Input
              size="small"
              style={{ width: 180 }}
              value={draftName}
              onChange={(e) => setDraftName(e.target.value)}
              onPressEnter={confirmSave}
              placeholder={isZh ? '输入快捷视图名称' : 'View name'}
              data-testid="library-save-view-input"
            />
            <Button
              size="small"
              type="primary"
              icon={<CheckOutlined />}
              onClick={confirmSave}
              data-testid="library-save-view-confirm"
            />
            <Button
              size="small"
              icon={<CloseOutlined />}
              onClick={() => setNaming(false)}
            />
          </Space>
        ) : null}
      </Space>
    </div>
  )
}
