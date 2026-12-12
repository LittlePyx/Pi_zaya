import './readerWideInspection.css'

export function addWideInspection(host: HTMLElement, tail: HTMLElement, kind: 'equation' | 'table', zh: boolean) {
  const button = document.createElement('button')
  button.type = 'button'
  button.className = 'kb-md-reader-block-shelf'
  button.setAttribute('data-kb-structured-extra', '1')
  button.dataset.testid = 'reader-wide-open'
  button.textContent = zh ? '全屏检视' : 'Full screen'
  tail.append(button)
  let dialog: HTMLDialogElement | undefined
  button.onclick = event => {
    event.stopPropagation()
    event.preventDefault()
    const source = host.matches('table, .katex-display') ? host
      : host.querySelector(kind === 'table' ? 'table' : '.katex-display, .katex')
    if (!source) return
    const clone = source.cloneNode(true) as HTMLElement
    clone.querySelectorAll('button, script, .kb-md-reader-block-shelf-tail').forEach(el => el.remove())
    for (const node of [clone, ...clone.querySelectorAll('*')]) {
      for (const attr of node.getAttributeNames()) {
        if (attr === 'id' || attr.startsWith('data-')) node.removeAttribute(attr)
      }
    }
    const raw = kind === 'table'
      ? Array.from(clone.querySelectorAll('tr'), row => Array.from(row.cells, cell => {
        const tmp = cell.cloneNode(true) as HTMLElement
        tmp.querySelectorAll('.katex').forEach(math => math.replaceWith(math.querySelector('annotation')?.textContent || ''))
        return tmp.textContent?.replace(/\s+/g, ' ').trim()
      }).join('\t')).join('\n')
      : Array.from(clone.querySelectorAll('annotation[encoding="application/x-tex"]'), el => el.textContent).join('\n')
    const modal = document.createElement('dialog')
    dialog = modal
    modal.className = 'kb-reader-wide'
    modal.dataset.testid = 'reader-wide'
    modal.setAttribute('aria-label', button.textContent || '')
    const header = document.createElement('header')
    const close = document.createElement('button')
    close.textContent = zh ? '关闭' : 'Close'
    close.onclick = () => modal.close()
    const copy = document.createElement('button')
    copy.textContent = (zh ? '复制 ' : 'Copy ') + (kind === 'table' ? 'TSV' : 'LaTeX')
    copy.disabled = !raw
    copy.onclick = async () => {
      try {
        await navigator.clipboard.writeText(raw)
        copy.textContent = zh ? '已复制' : 'Copied'
      } catch {
        const fallback = document.createElement('textarea')
        fallback.readOnly = true
        fallback.value = raw
        modal.append(fallback)
        fallback.select()
      }
    }
    header.append(copy, close)
    const body = document.createElement('section')
    body.append(clone)
    modal.append(header, body)
    modal.onclose = () => modal.remove()
    document.body.append(modal)
    modal.showModal()
  }
  return () => {
    dialog?.remove()
    button.remove()
  }
}
