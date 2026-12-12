import { useId, useLayoutEffect, useRef } from 'react'
import './dialogFocus.css'

const focusSelectors = 'a[href],button,input:not([type="hidden"]),textarea,select,[tabindex],[contenteditable="true"]'
const layers: HTMLElement[] = []

function controls(root: HTMLElement) {
  return Array.from(root.querySelectorAll<HTMLElement>(focusSelectors)).filter(el =>
    el.tabIndex >= 0 && !el.matches(':disabled') && !el.closest('[inert],[hidden],[aria-hidden="true"]')
    && el.getClientRects().length > 0 && getComputedStyle(el).visibility === 'visible',
  )
}

function restoreAttribute(el: HTMLElement, key: string, previous: string | null) {
  if (previous === null) el.removeAttribute(key)
  else el.setAttribute(key, previous)
}

export function cycleDialogTab(root: HTMLElement, event: KeyboardEvent) {
  const current = document.activeElement
  if (event.key !== 'Tab' || event.ctrlKey || event.altKey || event.metaKey) return
  const items = controls(root)
  const index = items.findIndex(el => el === current)
  if (index < 0 || (event.shiftKey ? index === 0 : index === items.length - 1)) {
    event.preventDefault()
    event.stopPropagation()
    const next = (event.shiftKey ? items.at(-1) : items[0]) ?? root
    next.focus()
  }
}

// A route can finish mounting after a modal has opened and try to autofocus
// its composer. Only temporarily hide siblings that were interactive on entry.
function isolateModal(root: HTMLElement) {
  const parent = root.parentElement
  if (!parent || root.getAttribute('aria-modal') !== 'true') return
  const disabled = new Set<HTMLElement>()
  const update = () => {
    if (layers.at(-1) !== root) return
    for (const sibling of parent.children) {
      if (sibling instanceof HTMLElement && sibling !== root && !sibling.inert) {
        sibling.inert = true
        disabled.add(sibling)
      }
    }
  }
  update()
  const observer = new MutationObserver(update)
  observer.observe(parent, { childList: true })
  return () => {
    observer.disconnect()
    for (const sibling of disabled) sibling.inert = false
  }
}

export function useDialogFocus(active: boolean, dismiss?: () => void) {
  const id = useId()
  const ref = useRef<HTMLDivElement>(null)
  const close = useRef(dismiss)
  useLayoutEffect(() => { close.current = dismiss }, [dismiss])

  useLayoutEffect(() => {
    const root = ref.current
    if (!root || !active) return
    const opener = document.activeElement instanceof HTMLElement && !root.contains(document.activeElement)
      ? document.activeElement : null
    const trigger = opener?.matches('[aria-haspopup="dialog"]') ? opener : null
    const expanded = trigger?.getAttribute('aria-expanded') ?? null
    const related = trigger?.getAttribute('aria-controls') ?? null
    trigger?.setAttribute('aria-expanded', 'true')
    trigger?.setAttribute('aria-controls', id)
    layers.push(root)
    const release = isolateModal(root)
    let disposed = false
    const enter = () => {
      if (disposed || !root.isConnected || layers.at(-1) !== root || root.contains(document.activeElement)) return
      const items = controls(root)
      const target = items.find(item => item.matches('[data-initial-focus]')) ?? items[0] ?? root
      target.focus({ preventScroll: true })
    }
    // Positioning may render the citation card hidden for its first layout.
    queueMicrotask(enter)
    const handleKey = (event: KeyboardEvent) => {
      if (layers.at(-1) !== root || event.isComposing || event.defaultPrevented) return
      const current = document.activeElement
      if (current && current !== document.body && !root.contains(current)) return
      if (event.key === 'Escape' && close.current) {
        event.preventDefault()
        event.stopPropagation()
        close.current()
        return
      }
      cycleDialogTab(root, event)
    }
    window.addEventListener('keydown', handleKey, true)
    if (release) window.addEventListener('focusin', enter, true)
    return () => {
      disposed = true
      window.removeEventListener('keydown', handleKey, true)
      window.removeEventListener('focusin', enter, true)
      release?.()
      const index = layers.lastIndexOf(root)
      if (index >= 0) layers.splice(index, 1)
      if (trigger?.getAttribute('aria-controls') === id) {
        restoreAttribute(trigger, 'aria-expanded', expanded)
        restoreAttribute(trigger, 'aria-controls', related)
      }
      if (opener?.isConnected && (root.contains(document.activeElement) || document.activeElement === document.body)) {
        opener.focus({ preventScroll: true })
      }
    }
  }, [active, id])
  return { ref, id, tabIndex: -1 }
}
