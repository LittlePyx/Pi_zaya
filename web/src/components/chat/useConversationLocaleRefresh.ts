import { useEffect, useRef } from 'react'

interface LocalePreferences {
  loaded: boolean
  uiLocale: string
  refsCardLocale: string
  localePreferencesRevision: number
  hydratedLocaleKey?: string | null
}

export function useConversationLocaleRefresh(
  activeConvId: string | null,
  conversationLoading: boolean,
  preferences: LocalePreferences,
  refresh: () => Promise<void>,
) {
  const previousKey = useRef<string | null>(null)
  const { loaded, uiLocale, refsCardLocale, localePreferencesRevision, hydratedLocaleKey } = preferences
  useEffect(() => {
    if (!loaded) return
    const nextKey = `${uiLocale}:${refsCardLocale}:${localePreferencesRevision}`
    if (previousKey.current === null) {
      const baselineKey = hydratedLocaleKey || nextKey
      previousKey.current = baselineKey
      if (baselineKey === nextKey) {
        // The initial message request already uses the server's saved preferences.
        return
      }
    }
    if (previousKey.current === nextKey || conversationLoading) return
    previousKey.current = nextKey
    if (activeConvId) void refresh()
  }, [activeConvId, conversationLoading, hydratedLocaleKey, loaded, uiLocale, refsCardLocale, localePreferencesRevision, refresh])
}
