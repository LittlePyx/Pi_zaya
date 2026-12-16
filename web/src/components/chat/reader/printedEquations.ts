import type { ReaderDocBlock } from '../../../api/references'

const printedAlt = /^Equation(?: \(((?:[A-Z]\.)?[1-9]\d{0,3}[a-z]?)\))? from the original PDF$/
const printedAsset = /^page_([1-9]\d{0,4})_eq_[1-9]\d{0,3}\.png$/

export function isPrintedEquationAlt(alt: string): boolean {
  return printedAlt.test(alt)
}

function assetName(image: HTMLImageElement): string {
  try {
    const url = new URL(image.getAttribute('src') || '', window.location.href)
    if (url.origin !== window.location.origin || url.pathname !== '/api/references/asset') return ''
    const paths = url.searchParams.getAll('path')
    if (paths.length !== 1 || !paths[0].includes('/assets/')) return ''
    return paths[0].split('/').at(-1) || ''
  } catch {
    return ''
  }
}

function count(keys: string[]) {
  const result = new Map<string, number>()
  for (const key of keys) result.set(key, (result.get(key) ?? 0) + 1)
  return result
}

export function bindPrintedEquations(
  root: HTMLElement,
  equations: ReaderDocBlock[],
  bind: (node: HTMLElement, block: ReaderDocBlock) => void,
): number {
  const blocks = equations.filter(b => b.conversion_fallback_kind === 'equation_image')
  if (!blocks.length) return 0
  const ids = count(equations.map(b => b.block_id))
  const anchors = count(equations.map(b => b.anchor_id))
  const assets = count(blocks.map(b => b.asset_name || ''))
  const tags = count(equations.map(b => String(b.page_start) + '/' + b.equation_tag))
  const markers: string[] = []
  const images = new Map<string, { page: string; tag: string; shell: HTMLElement }[]>()
  let page = ''
  for (const node of root.querySelectorAll<HTMLElement>('[data-kb-page-marker], img.kb-md-image')) {
    if (!(node instanceof HTMLImageElement)) {
      page = node.dataset.kbPageMarker || ''
      markers.push(page)
      continue
    }
    const alt = printedAlt.exec(node.alt)
    const asset = assetName(node)
    const shell = node.closest<HTMLElement>('.kb-md-image-link')
    if (!alt || !asset || !shell) continue
    const entries = images.get(asset) || []
    entries.push({ page, tag: alt[1] || '', shell })
    images.set(asset, entries)
  }
  const pages = count(markers)
  let bound = 0
  for (const block of blocks) {
    const asset = block.asset_name || ''
    const expected = printedAsset.exec(asset)?.[1]
    const tag = block.equation_tag || ''
    const matches = images.get(asset)
    if (!expected || pages.get(expected) !== 1 || Number(expected) !== block.page_start
        || block.page_start !== block.page_end || !block.block_id || ids.get(block.block_id) !== 1
        || !block.anchor_id || anchors.get(block.anchor_id) !== 1 || assets.get(asset) !== 1
        || (tag && tags.get(expected + '/' + tag) !== 1) || matches?.length !== 1
        || matches[0].page !== expected || matches[0].tag !== tag) continue
    const { shell } = matches[0]
    shell.dataset.kbPrintedEquation = asset
    bind(shell, block)
    bound++
  }
  return bound
}

export function printedEquationTarget(
  root: HTMLElement, block: ReaderDocBlock, blockId: string, anchorId: string,
): HTMLElement | null {
  if ((blockId && blockId !== block.block_id) || (anchorId && anchorId !== block.anchor_id)) return null
  return Array.from(root.querySelectorAll<HTMLElement>('[data-kb-printed-equation][data-kb-visible-equation-bound="1"]'))
    .find(n => n.dataset.kbPrintedEquation === block.asset_name && n.dataset.kbBlockId === block.block_id
      && n.dataset.kbAnchorId === block.anchor_id) || null
}
