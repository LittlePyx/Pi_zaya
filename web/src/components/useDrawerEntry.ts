import { useCallback, useRef, type KeyboardEvent } from 'react'
import { cycleDialogTab } from './useDialogFocus'

export function useDrawerEntry(onChange?: (open: boolean) => void) {
  const titleRef = useRef<HTMLSpanElement>(null)
  const afterOpenChange = useCallback((open: boolean) => {
    onChange?.(open)
    if (!open) return
    // The library initially focuses the outer wrapper. Put the cursor on an
    // operable control inside the named panel, without interrupting interaction.
    const panel = titleRef.current?.closest('[role="dialog"]')
    if (panel && !panel.contains(document.activeElement)) {
      panel.querySelector<HTMLButtonElement>('button.ant-drawer-close')?.focus({ preventScroll: true })
    }
  }, [onChange])
  // A maskless drawer can open a citation or image in a body portal.
  // Cycle within the panel on Tab without pulling focus from that child.
  const onKeyDown = useCallback((event: KeyboardEvent<HTMLDivElement>) => {
    if (event.defaultPrevented || event.key !== 'Tab') return
    const panel = titleRef.current?.closest<HTMLElement>('[role="dialog"]')
    if (panel?.contains(document.activeElement)) cycleDialogTab(panel, event.nativeEvent)
  }, [])
  return { titleRef, afterOpenChange, onKeyDown }
}
