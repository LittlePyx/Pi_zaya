import { useEffect, useMemo, useState } from 'react'
import { Typography } from 'antd'
import { FileSearchOutlined, MessageOutlined, BookOutlined } from '@ant-design/icons'
import {
  searchConversations,
  type ConversationSearchHit,
} from '../../api/conversationSearch'

const { Text } = Typography

interface SidebarConversationSearchPanelProps {
  keyword: string
  activeConvId: string | null
  loadedConversationIds: string[]
  S: Record<string, string>
  onOpenConversation: (conversationId: string) => void
}

export function SidebarConversationSearchPanel({
  keyword,
  activeConvId,
  loadedConversationIds,
  S,
  onOpenConversation,
}: SidebarConversationSearchPanelProps) {
  const cleanQuery = keyword.trim()
  const [searchState, setSearchState] = useState<{
    resolvedQuery: string
    loadingQuery: string
    hits: ConversationSearchHit[]
  }>({
    resolvedQuery: '',
    loadingQuery: '',
    hits: [],
  })

  useEffect(() => {
    if (cleanQuery.length < 2) {
      return undefined
    }
    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      setSearchState((prev) => ({ ...prev, loadingQuery: cleanQuery }))
      searchConversations(cleanQuery, {
        includeArchived: true,
        limit: 16,
        signal: controller.signal,
      })
        .then((res) => {
          if (controller.signal.aborted) return
          setSearchState({
            resolvedQuery: cleanQuery,
            loadingQuery: '',
            hits: Array.isArray(res?.items) ? res.items : [],
          })
        })
        .catch(() => {
          if (controller.signal.aborted) return
          setSearchState({
            resolvedQuery: cleanQuery,
            loadingQuery: '',
            hits: [],
          })
        })
    }, 220)

    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [cleanQuery])

  const loading = cleanQuery.length >= 2 && searchState.loadingQuery === cleanQuery
  const activeHits = useMemo(
    () => (cleanQuery.length >= 2 && searchState.resolvedQuery === cleanQuery ? searchState.hits : []),
    [cleanQuery, searchState.hits, searchState.resolvedQuery],
  )
  const loadedSet = useMemo(() => new Set(loadedConversationIds), [loadedConversationIds])

  const deepHits = useMemo(
    () =>
      activeHits.filter(
        (hit) =>
          Boolean(hit?.conversation_id)
          && (
            hit.match_scope === 'message'
            || hit.match_scope === 'source'
            || Boolean(hit.archived)
            || !loadedSet.has(hit.conversation_id)
          ),
      ),
    [activeHits, loadedSet],
  )

  if (cleanQuery.length < 2 || (!loading && deepHits.length === 0)) {
    return null
  }

  const scopeBadgeLabel = (hit: ConversationSearchHit) => {
    if (hit.match_scope === 'source') {
      return S.sidebar_search_scope_source || 'Paper'
    }
    if (hit.match_scope === 'message') {
      return S.sidebar_search_scope_message || 'Message'
    }
    return S.sidebar_search_scope_archived || 'Archived'
  }

  return (
    <div
      className="mb-1.5 rounded-lg border border-[var(--border)] bg-black/[0.02] p-1.5 dark:bg-white/[0.03]"
      data-testid="sidebar-deep-search-panel"
    >
      <div className="mb-1 flex items-center justify-between px-1">
        <span className="flex items-center gap-1 text-[11px] font-medium opacity-75">
          <FileSearchOutlined />
          <span>{S.sidebar_deep_search_title || 'Message & paper matches'}</span>
        </span>
        <Text type="secondary" className="!text-[11px]">
          {loading ? '…' : deepHits.length}
        </Text>
      </div>
      <div className="space-y-1">
        {deepHits.map((hit) => {
          const isActive = hit.conversation_id === activeConvId
          return (
            <button
              key={hit.conversation_id}
              type="button"
              onClick={() => onOpenConversation(hit.conversation_id)}
              data-testid="sidebar-deep-search-hit"
              className={`w-full rounded-md px-2 py-1.5 text-left text-xs transition-colors ${
                isActive
                  ? 'bg-[var(--accent-soft,rgba(22,119,255,0.12))] font-medium'
                  : 'hover:bg-black/[0.04] dark:hover:bg-white/[0.06]'
              }`}
            >
              <div className="flex items-center justify-between gap-1.5">
                <span className="flex min-w-0 items-center gap-1 font-medium">
                  {hit.match_scope === 'source' ? (
                    <BookOutlined className="shrink-0 opacity-65" />
                  ) : (
                    <MessageOutlined className="shrink-0 opacity-65" />
                  )}
                  <span className="truncate" title={hit.title}>
                    {hit.title}
                  </span>
                </span>
                <span className="shrink-0 rounded bg-black/[0.06] px-1.5 py-0.5 text-[10px] opacity-80 dark:bg-white/[0.1]">
                  {scopeBadgeLabel(hit)}
                </span>
              </div>
              {hit.bound_source_name ? (
                <div
                  className="mt-0.5 truncate text-[10px] opacity-65"
                  title={hit.bound_source_name.replace(/\.(?:en\.md|md)$/i, '')}
                >
                  {hit.bound_source_name.replace(/\.(?:en\.md|md)$/i, '')}
                </div>
              ) : null}
              {hit.snippet ? (
                <div className="mt-0.5 line-clamp-2 text-[11px] leading-snug opacity-75">
                  {hit.snippet
                    .replace(/<!--\s*kb_[a-z0-9_]+\s*:[^>]*-->/gi, '')
                    .replace(/\[\[\s*SUPPORT\s*:[^\]]*\]\]/gi, '')
                    .replace(/\[\[\s*CITE\s*:[^:\]\n]+:(\d{1,3})\s*\]\]/gi, '[$1]')
                    .replace(/\s*(?:已核对的原文要点|Source-grounded details?)\s*[:：][\s\S]*$/i, '')
                    .trim()}
                </div>
              ) : null}
            </button>
          )
        })}
      </div>
    </div>
  )
}
