export type LibraryPdfValidationReason = 'not_pdf' | 'corrupted_pdf'

export interface LibraryPdfValidationResult {
  ok: boolean
  reason?: LibraryPdfValidationReason
}

const STRUCTURAL_TRAILER_CHECK_MIN_BYTES = 128

function hasAsciiToken(bytes: Uint8Array, token: string): boolean {
  const target = Array.from(token, (ch) => ch.charCodeAt(0))
  if (bytes.length < target.length) return false
  for (let offset = 0; offset <= bytes.length - target.length; offset += 1) {
    let match = true
    for (let idx = 0; idx < target.length; idx += 1) {
      if (bytes[offset + idx] !== target[idx]) {
        match = false
        break
      }
    }
    if (match) return true
  }
  return false
}

export async function validateLibraryPdfFile(file: File): Promise<LibraryPdfValidationResult> {
  const name = String(file.name || '').trim().toLowerCase()
  const mime = String(file.type || '').trim().toLowerCase()
  if (!name.endsWith('.pdf') && mime !== 'application/pdf') {
    return { ok: false, reason: 'not_pdf' }
  }
  if (file.size < 5) {
    return { ok: false, reason: 'not_pdf' }
  }
  try {
    const prefix = new Uint8Array(await file.slice(0, 1024).arrayBuffer())
    if (!hasAsciiToken(prefix, '%PDF-')) {
      return { ok: false, reason: 'not_pdf' }
    }
    if (file.size >= STRUCTURAL_TRAILER_CHECK_MIN_BYTES) {
      const tailStart = Math.max(0, file.size - 8192)
      const tail = new Uint8Array(await file.slice(tailStart, file.size).arrayBuffer())
      if (!hasAsciiToken(tail, '%%EOF') && !hasAsciiToken(tail, 'startxref')) {
        return { ok: false, reason: 'corrupted_pdf' }
      }
    }
    return { ok: true }
  } catch {
    return { ok: false, reason: 'corrupted_pdf' }
  }
}

export async function isValidLibraryPdf(file: File): Promise<boolean> {
  const res = await validateLibraryPdfFile(file)
  return res.ok
}
