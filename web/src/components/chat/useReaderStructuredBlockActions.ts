import { addWideInspection } from './reader/readerWideInspection'
import { useEffect, type RefObject } from 'react'
import type { ReaderDocBlock } from '../../api/references'
import { buildCompareBoardItemId, type CompareBoardItem } from '../../stores/compareBoardStore'
import type { ReaderInspectableBlock } from './reader/ReaderBlockInspectorModal'
import type { ReaderPinnedBlock } from './reader/ReaderPinnedBlockDock'

export interface ReaderStructuredActionLabels {
  reader_block_ask?: string
  reader_block_ask_title?: string
  reader_block_pdf?: string
  reader_block_pdf_title?: string
  reader_block_pin?: string
  reader_block_pin_title?: string
  reader_block_unpin?: string
  reader_block_compare?: string
  reader_block_compare_active?: string
  reader_block_compare_title?: string
}

interface UseReaderStructuredBlockActionsOptions {
  contentRef: RefObject<HTMLDivElement | null>
  labels: ReaderStructuredActionLabels
  markdown: string
  onAskBlock: (prompt: string) => void
  onOpenInspector: (target: ReaderInspectableBlock) => void
  onTogglePinBlock?: (pinned: ReaderPinnedBlock) => void
  onToggleCompareBlock?: (item: CompareBoardItem) => void
  compareBoardIds?: string[]
  open: boolean
  pinnedBlockId?: string
  readerBlocks: ReaderDocBlock[]
  sourceName: string
  sourcePath: string
  uiLocale?: string
}

function compactText(raw: unknown, maxChars = 720): string {
  const s = String(raw || '').replace(/\s+/g, ' ').trim()
  if (!s) return ''
  return s.length <= maxChars ? s : `${s.slice(0, maxChars - 1).trimEnd()}…`
}

function sanitizePinnedPreviewClone(host: HTMLElement): { imageUrl?: string; previewHtml?: string } {
  const clone = host.cloneNode(true) as HTMLElement
  clone.querySelectorAll('.kb-md-reader-block-shelf-tail, script, button').forEach((el) => el.remove())
  const imgEl = clone.querySelector<HTMLImageElement>('img')
  const imageUrl = String(imgEl?.getAttribute('src') || '').trim() || undefined

  const allNodes = [clone, ...Array.from(clone.querySelectorAll<HTMLElement>('*'))]
  for (const node of allNodes) {
    node.removeAttribute('id')
    node.removeAttribute('data-testid')
    for (const attr of Array.from(node.attributes)) {
      if (attr.name.startsWith('data-kb-')) {
        node.removeAttribute(attr.name)
      }
    }
  }
  const html = clone.innerHTML.trim()
  return {
    imageUrl,
    previewHtml: html || undefined,
  }
}

export function buildReaderBlockFollowupPrompt(opts: {
  kind: 'figure' | 'table' | 'equation' | 'page'
  number?: number
  page?: number
  headingPath?: string
  sourceName: string
  snippet: string
  isZh: boolean
}): string {
  const pageTag = opts.page && opts.page > 0 ? `p.${opts.page}` : ''
  const blockTag = opts.kind === 'figure'
    ? `Fig.${opts.number ? ` ${opts.number}` : ''}`
    : opts.kind === 'table'
      ? `Table${opts.number ? ` ${opts.number}` : ''}`
      : opts.kind === 'equation'
        ? `Eq.${opts.number ? ` (${opts.number})` : ''}`
        : pageTag
  const metaParts = [opts.sourceName, opts.headingPath || '', blockTag, pageTag].filter(Boolean)
  const header = metaParts.join(' · ')
  if (opts.isZh) {
    const targetNoun = opts.kind === 'figure'
      ? '图表'
      : opts.kind === 'table'
        ? '表格数据与对比维度'
        : '公式各项符号含义与物理/数学作用'
    return `请结合本文上下文，逐项解释下述${targetNoun}及原文支撑结论（${header}）：\n\n${opts.snippet}`
  }
  const targetNounEn = opts.kind === 'figure'
    ? 'figure panels and takeaway'
    : opts.kind === 'table'
      ? 'table metrics and comparison takeaway'
      : 'equation terms and role in the method'
  return `Based on this paper, explain the ${targetNounEn} below (${header}):\n\n${opts.snippet}`
}

export function useReaderStructuredBlockActions({
  contentRef,
  labels,
  markdown,
  onAskBlock,
  onOpenInspector,
  onTogglePinBlock,
  onToggleCompareBlock,
  compareBoardIds = [],
  open,
  pinnedBlockId = '',
  readerBlocks,
  sourceName,
  sourcePath,
  uiLocale = 'zh',
}: UseReaderStructuredBlockActionsOptions) {
  const compareBoardIdsKey = compareBoardIds.join('|')
  useEffect(() => {
    if (!open || !contentRef.current || !sourcePath) return undefined
    const root = contentRef.current
    const compareIdSet = new Set(compareBoardIdsKey ? compareBoardIdsKey.split('|') : [])
    const blockById = new Map<string, ReaderDocBlock>()
    const blockByAnchor = new Map<string, ReaderDocBlock>()
    for (const blk of readerBlocks || []) {
      const bid = String(blk?.block_id || '').trim()
      const aid = String(blk?.anchor_id || '').trim()
      if (bid) blockById.set(bid, blk)
      if (aid && !blockByAnchor.has(aid)) blockByAnchor.set(aid, blk)
    }

    const isZh = String(uiLocale || 'zh').toLowerCase().startsWith('zh')
    const askLabel = labels.reader_block_ask || (isZh ? 'AI 解读' : 'Ask AI')
    const askTitle = labels.reader_block_ask_title || askLabel
    const pdfLabel = labels.reader_block_pdf || (isZh ? '原 PDF 页' : 'PDF Page')
    const pdfTitle = labels.reader_block_pdf_title || pdfLabel
    const pinLabel = labels.reader_block_pin || (isZh ? '钉住对照' : 'Pin')
    const unpinLabel = labels.reader_block_unpin || (isZh ? '取消钉住' : 'Unpin')
    const pinTitle = labels.reader_block_pin_title || pinLabel
    const compareLabel = labels.reader_block_compare || (isZh ? '加入对比板' : 'Compare')
    const compareActiveLabel = labels.reader_block_compare_active || (isZh ? '已在对比板' : 'In Pinboard')
    const compareTitle = labels.reader_block_compare_title || (isZh ? '加入跨论文图表对比板' : 'Pin to Cross-Paper Compare Board')

    const tails = Array.from(root.querySelectorAll<HTMLElement>('.kb-md-reader-block-shelf-tail'))
    const cleanup: Array<() => void> = []

    tails.forEach((tail, tailIndex) => {
      if (tail.querySelector('[data-kb-structured-extra="1"]')) return
      const shelfBtn = tail.querySelector<HTMLElement>('[data-testid="reader-block-shelf"]')
      const rawKind = String(
        shelfBtn?.getAttribute('data-kb-reader-block-kind')
        || tail.parentElement?.getAttribute('data-kb-anchor-kind')
        || '',
      ).trim().toLowerCase()
      if (rawKind !== 'figure' && rawKind !== 'table' && rawKind !== 'equation') return
      const kind = rawKind as 'figure' | 'table' | 'equation'

      const host = tail.parentElement as HTMLElement | null
      if (!host) return
      const anchoredNode = (
        host.hasAttribute('data-kb-block-id') || host.hasAttribute('data-kb-anchor-id')
          ? host
          : host.querySelector<HTMLElement>('[data-kb-block-id], [data-kb-anchor-id]')
      )
      const blockId = String(anchoredNode?.getAttribute('data-kb-block-id') || '').trim()
      const anchorId = String(anchoredNode?.getAttribute('data-kb-anchor-id') || '').trim()
      const matchedBlock = (blockId ? blockById.get(blockId) : undefined)
        || (anchorId ? blockByAnchor.get(anchorId) : undefined)

      const page = Math.max(
        0,
        Number(matchedBlock?.page_start || matchedBlock?.page_end || 0),
      )
      const numberAttr = Number(
        anchoredNode?.getAttribute('data-kb-anchor-number')
        || matchedBlock?.number
        || 0,
      )
      const number = Number.isFinite(numberAttr) && numberAttr > 0 ? Math.floor(numberAttr) : undefined
      const headingPath = String(matchedBlock?.heading_path || '').trim() || undefined
      const pinId = blockId || anchorId || `${kind}-${number || 0}-${page}-${tailIndex}`
      const isPinned = Boolean(pinnedBlockId && pinnedBlockId === pinId)

      const displayLabel = kind === 'figure'
        ? `Fig.${number ? ` ${number}` : ''}`
        : kind === 'table'
          ? `Table${number ? ` ${number}` : ''}`
          : `Eq.${number ? ` (${number})` : ''}`

      const makeTarget = (mode: 'pdf' | 'vision'): ReaderInspectableBlock => {
        const clone = host.cloneNode(true) as HTMLElement
        clone.querySelectorAll('.kb-md-reader-block-shelf-tail').forEach((el) => el.remove())
        const domSnippet = compactText(clone.textContent || '')
        const snippet = compactText(matchedBlock?.raw_text || matchedBlock?.text || domSnippet || `${kind} ${number || ''}`)
        const followupPrompt = buildReaderBlockFollowupPrompt({
          kind,
          number,
          page: page || 1,
          headingPath,
          sourceName,
          snippet,
          isZh,
        })
        return {
          mode,
          sourcePath,
          sourceName,
          kind,
          blockId: blockId || undefined,
          anchorId: anchorId || undefined,
          number,
          page: page > 0 ? page : 1,
          headingPath,
          snippet,
          followupPrompt,
        }
      }

      const eqClass = kind === 'equation' ? 'kb-md-reader-block-shelf-equation' : ''

      const askBtn = document.createElement('button')
      askBtn.type = 'button'
      askBtn.className = `kb-md-reader-block-shelf kb-md-reader-block-ask ${eqClass}`.trim()
      askBtn.title = askTitle
      askBtn.setAttribute('aria-label', askTitle)
      askBtn.setAttribute('data-testid', 'reader-block-ask')
      askBtn.setAttribute('data-kb-reader-block-kind', kind)
      askBtn.setAttribute('data-kb-structured-extra', '1')
      const askText = document.createElement('span')
      askText.className = 'kb-md-reader-block-shelf-text'
      askText.textContent = askLabel
      askBtn.appendChild(askText)
      const handleAsk = (event: Event) => {
        event.preventDefault()
        event.stopPropagation()
        const target = makeTarget('vision')
        if (kind === 'figure') {
          onOpenInspector(target)
        } else {
          onAskBlock(target.followupPrompt)
        }
      }
      askBtn.addEventListener('click', handleAsk)
      tail.appendChild(askBtn)

      const pdfBtn = document.createElement('button')
      pdfBtn.type = 'button'
      pdfBtn.className = `kb-md-reader-block-shelf kb-md-reader-block-pdf ${eqClass}`.trim()
      pdfBtn.title = pdfTitle
      pdfBtn.setAttribute('aria-label', pdfTitle)
      pdfBtn.setAttribute('data-testid', 'reader-block-pdf')
      pdfBtn.setAttribute('data-kb-reader-block-kind', kind)
      pdfBtn.setAttribute('data-kb-structured-extra', '1')
      const pdfText = document.createElement('span')
      pdfText.className = 'kb-md-reader-block-shelf-text'
      pdfText.textContent = page > 0 ? `${pdfLabel} p.${page}` : pdfLabel
      pdfBtn.appendChild(pdfText)
      const handlePdf = (event: Event) => {
        event.preventDefault()
        event.stopPropagation()
        onOpenInspector(makeTarget('pdf'))
      }
      pdfBtn.addEventListener('click', handlePdf)
      tail.appendChild(pdfBtn)

      let pinBtn: HTMLButtonElement | null = null
      let handlePin: ((event: Event) => void) | null = null
      if (onTogglePinBlock) {
        pinBtn = document.createElement('button')
        pinBtn.type = 'button'
        pinBtn.className = `kb-md-reader-block-shelf kb-md-reader-block-pin ${isPinned ? 'is-pinned' : ''} ${eqClass}`.trim()
        pinBtn.title = isPinned ? unpinLabel : pinTitle
        pinBtn.setAttribute('aria-label', isPinned ? unpinLabel : pinTitle)
        pinBtn.setAttribute('data-testid', 'reader-block-pin')
        pinBtn.setAttribute('data-kb-reader-block-kind', kind)
        pinBtn.setAttribute('data-kb-structured-extra', '1')
        const pinText = document.createElement('span')
        pinText.className = 'kb-md-reader-block-shelf-text'
        pinText.textContent = isPinned ? unpinLabel : pinLabel
        pinBtn.appendChild(pinText)
        handlePin = (event: Event) => {
          event.preventDefault()
          event.stopPropagation()
          const inspectorTarget = makeTarget('pdf')
          const { imageUrl, previewHtml } = sanitizePinnedPreviewClone(host)
          onTogglePinBlock({
            id: pinId,
            kind,
            label: displayLabel,
            page: inspectorTarget.page,
            headingPath,
            imageUrl,
            previewHtml,
            snippet: inspectorTarget.snippet || displayLabel,
            blockId: blockId || undefined,
            anchorId: anchorId || undefined,
            inspectorTarget,
          })
        }
        pinBtn.addEventListener('click', handlePin)
        tail.appendChild(pinBtn)
      }

      let compareBtn: HTMLButtonElement | null = null
      let handleCompare: ((event: Event) => void) | null = null
      if (onToggleCompareBlock) {
        const compareItemId = buildCompareBoardItemId(sourcePath, pinId)
        const inCompareBoard = compareIdSet.has(compareItemId)
        compareBtn = document.createElement('button')
        compareBtn.type = 'button'
        compareBtn.className = `kb-md-reader-block-shelf kb-md-reader-block-compare ${inCompareBoard ? 'is-pinned' : ''} ${eqClass}`.trim()
        compareBtn.title = inCompareBoard ? compareActiveLabel : compareTitle
        compareBtn.setAttribute('aria-label', inCompareBoard ? compareActiveLabel : compareTitle)
        compareBtn.setAttribute('data-testid', 'reader-block-compare')
        compareBtn.setAttribute('data-kb-reader-block-kind', kind)
        compareBtn.setAttribute('data-kb-structured-extra', '1')
        const compareText = document.createElement('span')
        compareText.className = 'kb-md-reader-block-shelf-text'
        compareText.textContent = inCompareBoard ? compareActiveLabel : compareLabel
        compareBtn.appendChild(compareText)
        handleCompare = (event: Event) => {
          event.preventDefault()
          event.stopPropagation()
          const inspectorTarget = makeTarget('pdf')
          const { imageUrl, previewHtml } = sanitizePinnedPreviewClone(host)
          onToggleCompareBlock({
            id: compareItemId,
            sourcePath,
            sourceName,
            kind,
            label: displayLabel,
            number,
            page: inspectorTarget.page,
            headingPath,
            imageUrl,
            previewHtml,
            snippet: inspectorTarget.snippet || displayLabel,
            blockId: blockId || undefined,
            anchorId: anchorId || undefined,
            addedAt: Date.now(),
          })
        }
        compareBtn.addEventListener('click', handleCompare)
        tail.appendChild(compareBtn)
      }

      if (kind !== 'figure') cleanup.push(addWideInspection(host, tail, kind, isZh))
      cleanup.push(() => {
        askBtn.removeEventListener('click', handleAsk)
        pdfBtn.removeEventListener('click', handlePdf)
        askBtn.remove()
        pdfBtn.remove()
        if (pinBtn && handlePin) {
          pinBtn.removeEventListener('click', handlePin)
          pinBtn.remove()
        }
        if (compareBtn && handleCompare) {
          compareBtn.removeEventListener('click', handleCompare)
          compareBtn.remove()
        }
      })
    })

    return () => {
      cleanup.forEach((fn) => fn())
    }
  }, [
    compareBoardIdsKey,
    contentRef,
    labels.reader_block_ask,
    labels.reader_block_ask_title,
    labels.reader_block_compare,
    labels.reader_block_compare_active,
    labels.reader_block_compare_title,
    labels.reader_block_pdf,
    labels.reader_block_pdf_title,
    labels.reader_block_pin,
    labels.reader_block_pin_title,
    labels.reader_block_unpin,
    markdown,
    onAskBlock,
    onOpenInspector,
    onToggleCompareBlock,
    onTogglePinBlock,
    open,
    pinnedBlockId,
    readerBlocks,
    sourceName,
    sourcePath,
    uiLocale,
  ])
}
