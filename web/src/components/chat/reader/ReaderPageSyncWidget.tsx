import { useState, type KeyboardEvent } from 'react'

export interface ReaderPageSyncWidgetProps {
  currentPage: number
  maxPage: number
  onJumpToPage: (targetPage: number) => void
  indicatorTitle?: string
  jumpGoLabel?: string
}

export function ReaderPageSyncWidget({
  currentPage,
  maxPage,
  onJumpToPage,
  indicatorTitle,
  jumpGoLabel,
}: ReaderPageSyncWidgetProps) {
  const [editing, setEditing] = useState(false)
  const [draftPage, setDraftPage] = useState('')

  if (maxPage <= 1) return null

  const openEditor = () => {
    setDraftPage(String(currentPage))
    setEditing((prev) => !prev)
  }

  const commitJump = () => {
    const parsed = Math.floor(Number(draftPage) || 0)
    if (Number.isFinite(parsed) && parsed >= 1) {
      const clamped = Math.max(1, Math.min(maxPage, parsed))
      onJumpToPage(clamped)
    }
    setEditing(false)
  }

  const handleKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key === 'Enter') {
      event.preventDefault()
      commitJump()
    } else if (event.key === 'Escape') {
      event.preventDefault()
      setEditing(false)
    }
  }

  return (
    <div className="kb-reader-page-sync" data-testid="reader-page-sync-widget">
      <button
        type="button"
        className={`kb-reader-page-indicator-btn ${editing ? 'is-open' : ''}`}
        onClick={openEditor}
        title={indicatorTitle || `PDF Page ${currentPage} / ${maxPage} (click to jump)`}
        data-testid="reader-page-indicator"
      >
        {`P${currentPage} / ${maxPage}`}
      </button>
      {editing ? (
        <span className="kb-reader-page-jump-form">
          <input
            type="number"
            min={1}
            max={maxPage}
            value={draftPage}
            onChange={(event) => setDraftPage(event.target.value)}
            onKeyDown={handleKeyDown}
            className="kb-reader-page-jump-input"
            aria-label="Target PDF page"
            autoFocus
            data-testid="reader-page-jump-input"
          />
          <button
            type="button"
            className="kb-reader-page-jump-go"
            onClick={commitJump}
            data-testid="reader-page-jump-go"
          >
            {jumpGoLabel || 'Go'}
          </button>
        </span>
      ) : null}
    </div>
  )
}
