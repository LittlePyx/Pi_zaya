import { useCallback, useEffect, useState } from 'react'
import type { ReaderContentViewMode } from './ReaderInlinePdfPane'

const PDF_EYE_CARE_STORAGE_KEY = 'kb:pdf-dark-invert:v1'
const PDF_EYE_CARE_EVENT = 'kb:pdf-dark-invert-changed'

function readStoredPdfEyeCare(): boolean {
  if (typeof window === 'undefined') return false
  try {
    return window.localStorage.getItem(PDF_EYE_CARE_STORAGE_KEY) === '1'
  } catch {
    return false
  }
}

export function usePdfEyeCareDarkFilter(): [boolean, () => void] {
  const [enabled, setEnabled] = useState<boolean>(() => readStoredPdfEyeCare())

  useEffect(() => {
    const sync = () => setEnabled(readStoredPdfEyeCare())
    window.addEventListener(PDF_EYE_CARE_EVENT, sync)
    return () => window.removeEventListener(PDF_EYE_CARE_EVENT, sync)
  }, [])

  const toggle = useCallback(() => {
    const next = !readStoredPdfEyeCare()
    try {
      window.localStorage.setItem(PDF_EYE_CARE_STORAGE_KEY, next ? '1' : '0')
    } catch {
      // ignore storage errors
    }
    setEnabled(next)
    window.dispatchEvent(new CustomEvent(PDF_EYE_CARE_EVENT))
  }, [])

  return [enabled, toggle]
}

interface UseReaderKeyboardShortcutsOptions {
  enabled: boolean
  modalBlocking?: boolean
  hasSourcePath: boolean
  viewMode: ReaderContentViewMode
  onChangeViewMode: (next: ReaderContentViewMode) => void
  canGoNextEvidence?: boolean
  canGoPrevEvidence?: boolean
  onGoNextEvidence?: () => void
  onGoPrevEvidence?: () => void
  hasOutline?: boolean
  onToggleOutline?: () => void
  onReturnToEvidence?: () => void
}

function isEditableElement(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false
  const tag = target.tagName.toLowerCase()
  if (tag === 'input' || tag === 'textarea' || tag === 'select') return true
  if (target.isContentEditable) return true
  if (target.closest('.ant-modal, [contenteditable="true"], input, textarea')) return true
  return false
}

export function useReaderKeyboardShortcuts({
  enabled,
  modalBlocking = false,
  hasSourcePath,
  viewMode,
  onChangeViewMode,
  canGoNextEvidence = false,
  canGoPrevEvidence = false,
  onGoNextEvidence,
  onGoPrevEvidence,
  hasOutline = false,
  onToggleOutline,
  onReturnToEvidence,
}: UseReaderKeyboardShortcutsOptions): void {
  useEffect(() => {
    if (!enabled || modalBlocking) return undefined

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey) return
      if (isEditableElement(event.target)) return

      const key = event.key.toLowerCase()
      if (key === 'j') {
        if (canGoNextEvidence && onGoNextEvidence) {
          event.preventDefault()
          onGoNextEvidence()
        }
      } else if (key === 'k') {
        if (canGoPrevEvidence && onGoPrevEvidence) {
          event.preventDefault()
          onGoPrevEvidence()
        }
      } else if (key === 'p' && hasSourcePath) {
        event.preventDefault()
        onChangeViewMode(viewMode === 'pdf' ? 'markdown' : 'pdf')
      } else if (key === 's' && hasSourcePath) {
        event.preventDefault()
        onChangeViewMode(viewMode === 'split' ? 'markdown' : 'split')
      } else if (key === 'o' && hasOutline && onToggleOutline) {
        event.preventDefault()
        onToggleOutline()
      } else if (key === 'r' && onReturnToEvidence) {
        event.preventDefault()
        onReturnToEvidence()
      }
    }

    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [
    canGoNextEvidence,
    canGoPrevEvidence,
    enabled,
    hasOutline,
    hasSourcePath,
    modalBlocking,
    onChangeViewMode,
    onGoNextEvidence,
    onGoPrevEvidence,
    onReturnToEvidence,
    onToggleOutline,
    viewMode,
  ])
}
