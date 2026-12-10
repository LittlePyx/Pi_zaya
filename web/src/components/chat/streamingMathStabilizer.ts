/**
 * Stabilizes incomplete LaTeX math delimiters during live LLM token streaming
 * so remark-math / KaTeX never flashes raw parse errors or broken underscore italics
 * before the closing `$$`, `\]`, `\)`, or `$` token arrives.
 *
 * Once a math block or inline math expression closes, the text passes through 100% unchanged.
 */

const CURRENCY_HEAD_RE = /^\d+(?:[.,]\d+)?(?:\s|$|[),.;:!?])/

function isEscapedAt(text: string, index: number): boolean {
  let backslashes = 0
  let cursor = index - 1
  while (cursor >= 0 && text[cursor] === '\\') {
    backslashes += 1
    cursor -= 1
  }
  return backslashes % 2 === 1
}

function looksLikeInlineMathTail(tailAfterDollar: string): boolean {
  if (!tailAfterDollar) return true
  if (/^\s/.test(tailAfterDollar)) return false
  if (CURRENCY_HEAD_RE.test(tailAfterDollar) && !/[\\^_{}=<>+\-*/]/.test(tailAfterDollar)) {
    return false
  }
  return true
}

export function stabilizeStreamingMarkdownMath(raw: string): string {
  const source = String(raw || '')
  if (!source) return source
  if (!source.includes('$') && !source.includes('\\[') && !source.includes('\\(')) {
    return source
  }

  let inFence = false
  let fenceChar = ''
  let fenceLen = 0
  let inInlineCode = false
  let inlineTickLen = 0

  let displayMode: '' | '$$' | '\\[' = ''
  let displayOpenIndex = -1
  let lastDisplayCloseEnd = 0

  const len = source.length
  let i = 0

  while (i < len) {
    const atLineStart = i === 0 || source[i - 1] === '\n'

    // Handle fenced code blocks at line start (up to 3 leading spaces)
    if (atLineStart && !inInlineCode && !displayMode) {
      let probe = i
      let spaces = 0
      while (probe < len && source[probe] === ' ' && spaces < 3) {
        probe += 1
        spaces += 1
      }
      const ch = source[probe]
      if (ch === '`' || ch === '~') {
        let count = 0
        while (probe + count < len && source[probe + count] === ch) {
          count += 1
        }
        if (count >= 3) {
          if (!inFence) {
            inFence = true
            fenceChar = ch
            fenceLen = count
          } else if (ch === fenceChar && count >= fenceLen) {
            inFence = false
            fenceChar = ''
            fenceLen = 0
          }
          const lineEnd = source.indexOf('\n', probe + count)
          if (lineEnd < 0) {
            i = len
            break
          }
          i = lineEnd + 1
          continue
        }
      }
    }

    if (inFence) {
      const nextNl = source.indexOf('\n', i)
      i = nextNl < 0 ? len : nextNl + 1
      continue
    }

    // Inline backtick code spans (only when not inside display math)
    if (!displayMode && source[i] === '`' && !isEscapedAt(source, i)) {
      let ticks = 0
      while (i + ticks < len && source[i + ticks] === '`') {
        ticks += 1
      }
      if (!inInlineCode) {
        inInlineCode = true
        inlineTickLen = ticks
      } else if (ticks === inlineTickLen) {
        inInlineCode = false
        inlineTickLen = 0
      }
      i += ticks
      continue
    }

    if (inInlineCode) {
      if (source[i] === '\n' && source[i + 1] === '\n') {
        // Blank line terminates unclosed inline backtick span in CommonMark
        inInlineCode = false
        inlineTickLen = 0
      }
      i += 1
      continue
    }

    // Display math `$$`
    if (source[i] === '$' && source[i + 1] === '$' && !isEscapedAt(source, i)) {
      if (!displayMode) {
        displayMode = '$$'
        displayOpenIndex = i
      } else if (displayMode === '$$') {
        displayMode = ''
        displayOpenIndex = -1
        lastDisplayCloseEnd = i + 2
      }
      i += 2
      continue
    }

    // Display math `\[` ... `\]`
    if (source[i] === '\\' && !isEscapedAt(source, i)) {
      const nextCh = source[i + 1]
      if (!displayMode && nextCh === '[') {
        displayMode = '\\['
        displayOpenIndex = i
        i += 2
        continue
      }
      if (displayMode === '\\[' && nextCh === ']') {
        displayMode = ''
        displayOpenIndex = -1
        lastDisplayCloseEnd = i + 2
        i += 2
        continue
      }
    }

    i += 1
  }

  // Never alter streaming code fences
  if (inFence) {
    return source
  }

  // Case 1: Unclosed display math block (`$$...` or `\[...`)
  if (displayMode && displayOpenIndex >= 0) {
    const prefix = source.slice(0, displayOpenIndex)
    const delimLen = 2
    const rawMathBody = source.slice(displayOpenIndex + delimLen).replace(/`/g, ' ')
    const cleanBody = rawMathBody.trim() || '…'
    const sep = !prefix || prefix.endsWith('\n') ? '' : '\n'
    return `${prefix}${sep}\`\`\`latex\n${cleanBody}\n\`\`\``
  }

  // Case 2: Check the trailing line (after last newline and last closed display block)
  // for unclosed `\(...` or unclosed inline `$...`
  const lastNewline = source.lastIndexOf('\n')
  const tailStart = Math.max(lastDisplayCloseEnd, lastNewline + 1)
  const tailLine = source.slice(tailStart)
  if (!tailLine) return source

  let tailInCode = false
  let tailTicks = 0
  let openParenMath = -1
  let openDollarIndex = -1

  let k = 0
  while (k < tailLine.length) {
    if (tailLine[k] === '`' && !isEscapedAt(tailLine, k)) {
      let ticks = 0
      while (k + ticks < tailLine.length && tailLine[k + ticks] === '`') ticks += 1
      if (!tailInCode) {
        tailInCode = true
        tailTicks = ticks
      } else if (ticks === tailTicks) {
        tailInCode = false
        tailTicks = 0
      }
      k += ticks
      continue
    }
    if (tailInCode) {
      k += 1
      continue
    }
    if (tailLine[k] === '\\' && !isEscapedAt(tailLine, k)) {
      const nxt = tailLine[k + 1]
      if (nxt === '(' && openParenMath < 0 && openDollarIndex < 0) {
        openParenMath = k
        k += 2
        continue
      }
      if (nxt === ')' && openParenMath >= 0) {
        openParenMath = -1
        k += 2
        continue
      }
    }
    if (
      openParenMath < 0
      && tailLine[k] === '$'
      && tailLine[k + 1] !== '$'
      && (k === 0 || tailLine[k - 1] !== '$')
      && !isEscapedAt(tailLine, k)
    ) {
      if (openDollarIndex < 0) {
        const candidateTail = tailLine.slice(k + 1)
        if (looksLikeInlineMathTail(candidateTail)) {
          openDollarIndex = k
        }
      } else {
        openDollarIndex = -1
      }
    }
    k += 1
  }

  if (tailInCode) return source

  const unclosedRelIndex = openParenMath >= 0 ? openParenMath : openDollarIndex
  if (unclosedRelIndex >= 0) {
    const absIndex = tailStart + unclosedRelIndex
    const before = source.slice(0, absIndex)
    const pendingInline = source.slice(absIndex).replace(/`/g, '')
    return `${before}\`${pendingInline}\``
  }

  return source
}
