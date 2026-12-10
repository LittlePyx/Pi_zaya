import { useEffect, useRef } from 'react'
import type { ReaderOutlineItem } from './useReaderOutline'

interface ReaderOutlinePanelProps {
  items: ReaderOutlineItem[]
  activeItemId: string
  onSelectItem: (item: ReaderOutlineItem) => void
  titleLabel: string
  citationHeatTooltip?: string
}

export function ReaderOutlinePanel({
  items,
  activeItemId,
  onSelectItem,
  titleLabel,
  citationHeatTooltip,
}: ReaderOutlinePanelProps) {
  const activeButtonRef = useRef<HTMLButtonElement | null>(null)

  useEffect(() => {
    activeButtonRef.current?.scrollIntoView({ block: 'nearest' })
  }, [activeItemId])

  return (
    <div className="kb-reader-outline-panel" data-testid="reader-outline-panel">
      <div className="kb-reader-outline-head">
        <div className="kb-reader-outline-title">{titleLabel}</div>
        <div className="kb-reader-outline-count">{items.length}</div>
      </div>
      <div className="kb-reader-outline-list">
        {items.map((item, index) => {
          const isActive = item.id === activeItemId
          const citationHits = Number(item.citationHits || 0)
          const heatTitle = citationHits > 0
            ? (citationHeatTooltip || '{n} cited excerpt(s) in this section').replace('{n}', String(citationHits))
            : undefined
          return (
            <button
              key={item.id}
              ref={isActive ? activeButtonRef : null}
              type="button"
              className={`kb-reader-outline-item ${isActive ? 'is-active' : ''} ${citationHits > 0 ? 'has-citation-heat' : ''}`}
              style={{ ['--kb-outline-depth' as string]: item.depth }}
              title={item.headingPath}
              onClick={() => onSelectItem(item)}
              data-testid={`reader-outline-item-${index}`}
            >
              <span className="kb-reader-outline-item-label">{item.label}</span>
              {citationHits > 0 ? (
                <span
                  className="kb-reader-outline-heat"
                  title={heatTitle}
                  data-testid="reader-outline-citation-heat"
                >
                  {citationHits}
                </span>
              ) : null}
            </button>
          )
        })}
      </div>
    </div>
  )
}
