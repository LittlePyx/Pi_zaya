import { useLayoutEffect, type RefObject } from 'react'

export function useFollowAnswer(scrollRef: RefObject<HTMLDivElement | null>, change: string | null | undefined, running = true) {
  useLayoutEffect(() => {
    const el = scrollRef.current
    if (!el) return
    const timer = window.requestAnimationFrame(() => {
      el.scrollTop = el.scrollHeight
    })
    return () => window.cancelAnimationFrame(timer)
  }, [scrollRef, change, running])
}
