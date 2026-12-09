/* eslint-disable react-hooks/set-state-in-effect */

import { useCallback, useEffect, useRef, useState } from 'react'

export type ReasoningMode = 'fast' | 'deep'

const STORAGE_PREFIX = 'kb:chat-reasoning-mode:v1'

export function normalizeReasoningMode(value: unknown): ReasoningMode {
  const raw = String(value || '').trim().toLowerCase().replace(/-/g, '_')
  if (['deep', 'thinking', 'reason', 'reasoning', 'pro', 'max'].includes(raw)) return 'deep'
  return 'fast'
}

function readUrlOverride(): ReasoningMode | null {
  if (typeof window === 'undefined') return null
  try {
    const params = new URLSearchParams(window.location.search)
    const raw = params.get('reasoning_mode') || params.get('reasoning')
    return raw === null ? null : normalizeReasoningMode(raw)
  } catch {
    return null
  }
}

function storageKey(conversationId?: string | null) {
  const conv = String(conversationId || '').trim()
  return conv ? `${STORAGE_PREFIX}:${encodeURIComponent(conv)}` : ''
}

function loadMode(conversationId?: string | null): ReasoningMode {
  const override = readUrlOverride()
  if (override !== null) return override
  if (typeof window === 'undefined') return 'fast'
  const key = storageKey(conversationId)
  if (!key) return 'fast'
  try {
    return normalizeReasoningMode(window.localStorage.getItem(key))
  } catch {
    return 'fast'
  }
}

function saveMode(conversationId: string, mode: ReasoningMode) {
  if (typeof window === 'undefined') return
  const key = storageKey(conversationId)
  if (!key) return
  try {
    window.localStorage.setItem(key, mode)
  } catch {
    // Private browsing may reject storage; in-memory state still works.
  }
}

export function useReasoningMode(activeConversationId?: string | null) {
  const [mode, setMode] = useState<ReasoningMode>(() => loadMode(null))
  const [ownerConversationId, setOwnerConversationId] = useState('')
  const pendingForNewConversationRef = useRef<ReasoningMode | null>(null)

  useEffect(() => {
    const convId = String(activeConversationId || '').trim()
    if (!convId) {
      setOwnerConversationId('')
      return
    }
    const pending = pendingForNewConversationRef.current
    if (pending !== null) {
      pendingForNewConversationRef.current = null
      setMode(pending)
      setOwnerConversationId(convId)
      saveMode(convId, pending)
      return
    }
    setMode(loadMode(convId))
    setOwnerConversationId(convId)
  }, [activeConversationId])

  useEffect(() => {
    const convId = String(activeConversationId || '').trim()
    if (!convId || ownerConversationId !== convId) return
    saveMode(convId, mode)
  }, [activeConversationId, mode, ownerConversationId])

  const setModeForConversation = useCallback((next: ReasoningMode) => {
    const normalized = normalizeReasoningMode(next)
    const convId = String(activeConversationId || '').trim()
    if (!convId) {
      pendingForNewConversationRef.current = normalized
    } else {
      setOwnerConversationId(convId)
    }
    setMode(normalized)
  }, [activeConversationId])

  return { mode, setMode: setModeForConversation }
}
