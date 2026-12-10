const RAW_STRUCTURED_CITE_RE = /\[\[\s*CITE\s*:[^:\]\n]+:(\d{1,3})\s*\]\]/gi
const RAW_SUPPORT_MARKER_RE = /\[\[\s*SUPPORT\s*:[^\]]*\]\]/gi
const RAW_KB_HTML_COMMENT_RE = /<!--\s*kb_[a-z0-9_]+\s*:[^>]*-->/gi
const RENDERED_KB_CITE_LINK_RE = /\[(?:\[[^\]]+\]|[^\]]+)\]\(#kb-cite-[^)\n]+\)/g
const PLAIN_NUMERIC_CITE_RE = /(?<!\[)\[(\d{1,3})\](?!\]|\(#kb-cite-)/g
const STITCHED_GROUNDED_TAIL_RE = /^(?:[*_>\-\s]*)?(?:已核对的原文要点|Source-grounded details?)\s*[:：]\s*([\s\S]*)$/i
const HORIZONTAL_RULE_BLOCK_RE = /^\s*(?:-\s*-\s*-[-*\s]*|\*\s*\*\s*\*[*\s]*|_\s*_\s*_[_\s]*)\s*$/
const METRIC_DUMP_TAIL_RE = /(?:↑|↓|\b(?:higher|lower)\s+is\s+better\b|(?:\b(?:PSNR|SSIM|LPIPS|RMSE|MAE)\b[^.\n]{0,40}=))/i
const NOTE_PARAGRAPH_HEAD_RE = /^(?:[*_>\-\s]*)?(?:注|注意|说明|证据边界|局限说明|Note|Notes|Limits?)\s*[:：]/i
const PREPENDED_SHELL_PREFIX_RE = /^(?:论文摘要的核心主张是\s*[:：]|摘要的核心主张是\s*[:：]|The\s+(?:paper'?s\s+)?abstract\s+(?:core\s+)?claim\s+is\s*:|该方法|This\s+method\s+)/i

interface ExtractedCitationToken {
  num: number
  token: string
  hintTerms: string[]
}

function stripCitationsAndFormatting(text: string): string {
  return String(text || '')
    .replace(RENDERED_KB_CITE_LINK_RE, ' ')
    .replace(RAW_STRUCTURED_CITE_RE, ' ')
    .replace(PLAIN_NUMERIC_CITE_RE, ' ')
    .replace(/[*_`>#~]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
}

function collectCitedNumbers(text: string): Set<number> {
  const nums = new Set<number>()
  const src = String(text || '')
  for (const match of src.matchAll(/\[(?:\[)?(?:R)?(\d{1,3})(?:\])?\]\(#kb-cite-[^)\n]+\)/gi)) {
    const n = Number(match[1] || 0)
    if (n > 0) nums.add(n)
  }
  for (const match of src.matchAll(PLAIN_NUMERIC_CITE_RE)) {
    const n = Number(match[1] || 0)
    if (n > 0) nums.add(n)
  }
  return nums
}

function extractHintTermsFromTextOrLink(source: string): string[] {
  const terms = new Set<string>()
  const stopWords = new Set([
    'source', 'cite', 'http', 'https', 'abstract', 'introduction',
    'method', 'methods', 'results', 'discussion', 'pdf', 'ref',
  ])
  for (const word of source.matchAll(/[A-Za-z][A-Za-z0-9-]{2,}|\b(?:19|20)\d{2}\b/g)) {
    const clean = String(word[0] || '').toLowerCase()
    if (!clean || stopWords.has(clean) || clean.startsWith('kb-cite-')) continue
    terms.add(clean)
    for (const part of clean.split('-')) {
      if (part.length >= 3 && !stopWords.has(part) && !/^\d+$/.test(part)) {
        terms.add(part)
      }
    }
  }
  return Array.from(terms)
}

function extractCitationTokens(text: string, preferRenderedLinks: boolean): ExtractedCitationToken[] {
  const out: ExtractedCitationToken[] = []
  const seen = new Set<number>()
  const src = String(text || '')
  const contextHints = extractHintTermsFromTextOrLink(stripCitationsAndFormatting(src))
  if (preferRenderedLinks) {
    for (const match of src.matchAll(/\[(?:\[)?(\d{1,3})(?:\])?\]\(#kb-cite-[^)\n]+\)/g)) {
      const num = Number(match[1] || 0)
      const token = String(match[0] || '').trim()
      if (num > 0 && token && !seen.has(num)) {
        seen.add(num)
        const linkHints = extractHintTermsFromTextOrLink(token)
        out.push({
          num,
          token,
          hintTerms: Array.from(new Set([...linkHints, ...contextHints])),
        })
      }
    }
    return out
  }
  for (const match of src.matchAll(PLAIN_NUMERIC_CITE_RE)) {
    const num = Number(match[1] || 0)
    if (num > 0 && !seen.has(num)) {
      seen.add(num)
      out.push({
        num,
        token: `[${num}]`,
        hintTerms: contextHints,
      })
    }
  }
  return out
}

function appendCitationTokenToSingleLine(line: string, token: string): string {
  const trimmed = String(line || '').trimEnd()
  if (!trimmed) return token
  const terminalMatch = trimmed.match(/([。！？.!?]+)\s*$/)
  if (terminalMatch && typeof terminalMatch.index === 'number') {
    const stem = trimmed.slice(0, terminalMatch.index).trimEnd()
    return `${stem} ${token}${terminalMatch[1]}`
  }
  return `${trimmed} ${token}`
}

function scoreCandidateText(raw: string, hintTerms: string[]): number {
  if (!hintTerms.length) return 0
  const lower = stripCitationsAndFormatting(raw).toLowerCase()
  let score = 0
  for (const term of hintTerms) {
    if (lower.includes(term)) score += /^\d{4}$/.test(term) ? 2 : 3
  }
  if (score > 0 && !collectCitedNumbers(raw).size) score += 1
  return score
}

function appendCitationTokenToParagraph(paragraph: string, item: ExtractedCitationToken): string {
  const lines = String(paragraph || '').split('\n')
  if (lines.length <= 1) {
    return appendCitationTokenToSingleLine(paragraph, item.token)
  }
  let bestLineIdx = -1
  let bestScore = 0
  let fallbackLineIdx = -1
  for (let i = 0; i < lines.length; i += 1) {
    const trimmed = String(lines[i] || '').trim()
    if (!trimmed || HORIZONTAL_RULE_BLOCK_RE.test(trimmed) || NOTE_PARAGRAPH_HEAD_RE.test(trimmed)) continue
    fallbackLineIdx = i
    const score = scoreCandidateText(trimmed, item.hintTerms)
    if (score > bestScore) {
      bestScore = score
      bestLineIdx = i
    }
  }
  const targetLine = bestLineIdx >= 0 ? bestLineIdx : fallbackLineIdx
  if (targetLine < 0) return appendCitationTokenToSingleLine(paragraph, item.token)
  lines[targetLine] = appendCitationTokenToSingleLine(lines[targetLine], item.token)
  return lines.join('\n')
}

function findBestRescueParagraphIndex(paragraphs: string[], startIndex: number, item: ExtractedCitationToken): number {
  let fallbackIndex = -1
  let bestIndex = -1
  let bestScore = 0

  for (let i = startIndex; i < paragraphs.length; i += 1) {
    const raw = String(paragraphs[i] || '').trim()
    if (!raw || HORIZONTAL_RULE_BLOCK_RE.test(raw) || NOTE_PARAGRAPH_HEAD_RE.test(raw)) continue
    if (!/[:：]\s*$/.test(raw)) {
      fallbackIndex = i
    }
    const score = scoreCandidateText(raw, item.hintTerms)
    if (score > bestScore) {
      bestScore = score
      bestIndex = i
    }
  }

  if (bestIndex >= 0) return bestIndex
  if (fallbackIndex >= 0) return fallbackIndex
  for (let i = paragraphs.length - 1; i >= startIndex; i -= 1) {
    if (String(paragraphs[i] || '').trim() && !HORIZONTAL_RULE_BLOCK_RE.test(paragraphs[i])) return i
  }
  return -1
}

function rescueMissingCitationsIntoParagraphs(
  paragraphs: string[],
  startIndex: number,
  sourceText: string,
  hasRenderedCiteLinks: boolean,
): void {
  const remainingSlice = paragraphs.slice(startIndex).join('\n\n')
  const existingNums = collectCitedNumbers(remainingSlice)
  const tokens = extractCitationTokens(sourceText, hasRenderedCiteLinks)
  for (const item of tokens) {
    if (existingNums.has(item.num)) continue
    const targetIdx = findBestRescueParagraphIndex(paragraphs, startIndex, item)
    if (targetIdx >= startIndex) {
      paragraphs[targetIdx] = appendCitationTokenToParagraph(paragraphs[targetIdx], item)
      existingNums.add(item.num)
    }
  }
}

function extractKeyContentUnits(text: string): string[] {
  const plain = stripCitationsAndFormatting(text)
    .replace(/^(?:论文摘要的核心主张是|摘要的核心主张是)\s*[:：]\s*/i, '')
    .toLowerCase()
  const units = new Set<string>()
  for (const match of plain.matchAll(/[a-z0-9]{2,}/g)) {
    units.add(match[0])
  }
  const cjk = plain.replace(/[^\u4e00-\u9fff]/g, '')
  for (let i = 0; i + 1 < cjk.length; i += 1) {
    units.add(cjk.slice(i, i + 2))
  }
  return Array.from(units)
}

function isRedundantLeadingShellParagraph(paragraph: string, restBody: string): boolean {
  const trimmed = String(paragraph || '').trim()
  if (!trimmed) return false
  if (trimmed.includes('\n') || /^[-*+\d#|>]|^```/.test(trimmed)) return false
  const plain = stripCitationsAndFormatting(trimmed)
  if (!plain || plain.length > 140) return false
  const sentenceEndings = plain.match(/[。！？.!?]/g) || []
  if (sentenceEndings.length > 1) return false

  const units = extractKeyContentUnits(trimmed)
  if (units.length < 3) return false
  const restUnits = new Set(extractKeyContentUnits(restBody))
  let hits = 0
  for (const unit of units) {
    if (restUnits.has(unit)) hits += 1
  }
  const coverage = hits / units.length
  if (PREPENDED_SHELL_PREFIX_RE.test(plain)) {
    return coverage >= 0.45
  }
  return coverage >= 0.78
}

export function cleanUserFacingAssistantText(value: string): string {
  const input = String(value || '')
  if (!input.trim()) return input

  const text = input
    .replace(RAW_KB_HTML_COMMENT_RE, '')
    .replace(RAW_SUPPORT_MARKER_RE, '')
    .replace(RAW_STRUCTURED_CITE_RE, '[$1]')
    .replace(/\*\*Limits\s*[:：]\*\*(?=\s*[\u4e00-\u9fff])/g, '**证据边界：**')
    .replace(/\n[ \t]*(---+|\*\*\*+|___+)[ \t]*\n/g, '\n\n$1\n\n')
    .replace(/\n(?=(?:[*_>\-\s]*)?(?:已核对的原文要点|Source-grounded details?)\s*[:：])/gi, '\n\n')

  const hasRenderedCiteLinks = /\]\(#kb-cite-[^)\n]+\)/.test(text)
  const paragraphs = text.split(/\n{2,}/)

  while (paragraphs.length >= 2) {
    const lastIdx = paragraphs.length - 1
    const lastPara = String(paragraphs[lastIdx] || '').trim()
    const tailMatch = lastPara.match(STITCHED_GROUNDED_TAIL_RE)
    if (!tailMatch) break

    const tailContent = String(tailMatch[1] || '').trim()
    paragraphs.pop()
    while (paragraphs.length > 0 && HORIZONTAL_RULE_BLOCK_RE.test(String(paragraphs[paragraphs.length - 1] || ''))) {
      paragraphs.pop()
    }

    if (tailContent && !METRIC_DUMP_TAIL_RE.test(tailContent) && paragraphs.length > 0) {
      rescueMissingCitationsIntoParagraphs(paragraphs, 0, tailContent, hasRenderedCiteLinks)
    }
  }

  let dropCount = 0
  while (paragraphs.length - dropCount >= 2 && dropCount < 4) {
    const candidate = paragraphs[dropCount]
    const remaining = paragraphs.slice(dropCount + 1).join('\n\n')
    if (!isRedundantLeadingShellParagraph(candidate, remaining)) break
    rescueMissingCitationsIntoParagraphs(paragraphs, dropCount + 1, candidate, hasRenderedCiteLinks)
    dropCount += 1
  }
  const cleanedParagraphs = dropCount > 0 ? paragraphs.slice(dropCount) : paragraphs

  return cleanedParagraphs.join('\n\n').trimEnd()
}
