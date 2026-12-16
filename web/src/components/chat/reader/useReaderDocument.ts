/* eslint-disable react-hooks/set-state-in-effect */

import { useEffect, useRef, useState } from 'react'
import {
  referencesApi,
  type ReaderDocAnchor,
  type ReaderDocBlock,
  type ReaderDocLocatorRequest,
  type ReaderDocLocatorResolution,
  type ReaderDocResponse,
} from '../../../api/references'
import { normalizeCiteDetail, type CiteDetail } from '../citationState'
import { readerCitation } from './readerCitationScopes'

interface UseReaderDocumentOptions {
  open: boolean
  sourcePath: string
  sourceName: string
  documentOverride?: ReaderDocResponse | null
  locator?: ReaderDocLocatorRequest
  verifyRequestId?: number
  onBeforeLoad?: () => void
}

interface ReaderDocumentState {
  loading: boolean
  error: string
  markdown: string
  readerAnchors: ReaderDocAnchor[]
  readerBlocks: ReaderDocBlock[]
  locatorResolution: ReaderDocLocatorResolution | null
  citeDetails: CiteDetail[]
  resolvedName: string
}

function normalizeReaderCiteDetails(value: unknown): CiteDetail[] {
  if (!Array.isArray(value)) return []
  const out: CiteDetail[] = []
  const seen = new Set<string>()
  for (const raw of value) {
    const detail = normalizeCiteDetail(raw)
    if (!detail) continue
    const key = String(detail.anchor || '').trim()
    if (!key || seen.has(key)) continue
    seen.add(key)
    out.push(readerCitation(detail, raw))
  }
  return out
}

interface CachedClientReaderDoc {
  markdown: string
  anchors: ReaderDocAnchor[]
  blocks: ReaderDocBlock[]
  citeDetails: CiteDetail[]
  resolvedName: string
}

const CLIENT_READER_DOC_CACHE = new Map<string, CachedClientReaderDoc>()
const MAX_CLIENT_READER_DOCS = 8

function normalizeSourceCacheKey(sourcePath: string): string {
  return String(sourcePath || '').trim().replace(/\\/g, '/').toLowerCase()
}

export function clearClientReaderDocCache(): void {
  CLIENT_READER_DOC_CACHE.clear()
}

export function useReaderDocument({
  open,
  sourcePath,
  sourceName,
  documentOverride,
  locator,
  verifyRequestId,
  onBeforeLoad,
}: UseReaderDocumentOptions): ReaderDocumentState {
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [markdown, setMarkdown] = useState('')
  const [readerAnchors, setReaderAnchors] = useState<ReaderDocAnchor[]>([])
  const [readerBlocks, setReaderBlocks] = useState<ReaderDocBlock[]>([])
  const [locatorResolution, setLocatorResolution] = useState<ReaderDocLocatorResolution | null>(null)
  const [citeDetails, setCiteDetails] = useState<CiteDetail[]>([])
  const [resolvedName, setResolvedName] = useState('')
  const beforeLoadRef = useRef<UseReaderDocumentOptions['onBeforeLoad']>(onBeforeLoad)
  const activeSourceKeyRef = useRef('')

  useEffect(() => {
    beforeLoadRef.current = onBeforeLoad
  }, [onBeforeLoad])

  useEffect(() => {
    if (!open || !sourcePath) {
      activeSourceKeyRef.current = ''
      setLoading(false)
      setError('')
      setMarkdown('')
      setReaderAnchors([])
      setReaderBlocks([])
      setLocatorResolution(null)
      setCiteDetails([])
      setResolvedName('')
      return
    }
    let cancelled = false
    const sourceKey = normalizeSourceCacheKey(sourcePath)
    const isSameLoadedSource = activeSourceKeyRef.current === sourceKey
    beforeLoadRef.current?.()
    setError('')

    if (documentOverride) {
      activeSourceKeyRef.current = sourceKey
      setMarkdown(String(documentOverride.markdown || ''))
      setReaderAnchors(Array.isArray(documentOverride.anchors) ? documentOverride.anchors : [])
      setReaderBlocks(Array.isArray(documentOverride.blocks) ? documentOverride.blocks : [])
      setLocatorResolution(documentOverride.locator_resolution || null)
      setCiteDetails(normalizeReaderCiteDetails(documentOverride.cite_details || documentOverride.reference_cite_details))
      setResolvedName(String(documentOverride.source_name || sourceName || '').trim())
      setLoading(false)
      return () => {
        cancelled = true
      }
    }

    // A previous visit is not evidence that the saved passage still exists.
    const warmDoc = verifyRequestId === undefined ? CLIENT_READER_DOC_CACHE.get(sourceKey) : undefined
    if (warmDoc) {
      activeSourceKeyRef.current = sourceKey
      if (!isSameLoadedSource) {
        setMarkdown(warmDoc.markdown)
        setReaderAnchors(warmDoc.anchors)
        setReaderBlocks(warmDoc.blocks)
        setCiteDetails(warmDoc.citeDetails)
        setResolvedName(warmDoc.resolvedName || sourceName)
      }
      setLocatorResolution(null)
      setLoading(false)
    } else {
      activeSourceKeyRef.current = ''
      setLoading(true)
      setMarkdown('')
      setReaderAnchors([])
      setReaderBlocks([])
      setLocatorResolution(null)
      setCiteDetails([])
    }

    const ctrl = new AbortController()
    referencesApi.readerDoc(sourcePath, { signal: ctrl.signal }, locator)
      .then((res) => {
        if (cancelled) return
        const nextMarkdown = String(res.markdown || '')
        const nextAnchors = Array.isArray(res.anchors) ? res.anchors : []
        const nextBlocks = Array.isArray(res.blocks) ? res.blocks : []
        const nextCites = normalizeReaderCiteDetails(res.cite_details || res.reference_cite_details)
        const nextName = String(res.source_name || sourceName || '').trim()
        activeSourceKeyRef.current = sourceKey
        setMarkdown(nextMarkdown)
        setReaderAnchors(nextAnchors)
        setReaderBlocks(nextBlocks)
        setLocatorResolution(res.locator_resolution || null)
        setCiteDetails(nextCites)
        setResolvedName(nextName)
        if (nextMarkdown) {
          if (CLIENT_READER_DOC_CACHE.has(sourceKey)) {
            CLIENT_READER_DOC_CACHE.delete(sourceKey)
          } else if (CLIENT_READER_DOC_CACHE.size >= MAX_CLIENT_READER_DOCS) {
            const oldestKey = CLIENT_READER_DOC_CACHE.keys().next().value
            if (oldestKey) CLIENT_READER_DOC_CACHE.delete(oldestKey)
          }
          CLIENT_READER_DOC_CACHE.set(sourceKey, {
            markdown: nextMarkdown,
            anchors: nextAnchors,
            blocks: nextBlocks,
            citeDetails: nextCites,
            resolvedName: nextName,
          })
        } else {
          CLIENT_READER_DOC_CACHE.delete(sourceKey)
        }
      })
      .catch((err) => {
        if (cancelled) return
        activeSourceKeyRef.current = ''
        CLIENT_READER_DOC_CACHE.delete(sourceKey)
        setMarkdown('')
        setReaderAnchors([])
        setReaderBlocks([])
        setLocatorResolution(null)
        setCiteDetails([])
        setError(err instanceof Error ? err.message : 'Failed to load reader document')
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => {
      cancelled = true
      ctrl.abort()
    }
  }, [documentOverride, locator, open, sourceName, sourcePath, verifyRequestId])

  return {
    loading,
    error,
    markdown,
    readerAnchors,
    readerBlocks,
    locatorResolution,
    citeDetails,
    resolvedName,
  }
}
