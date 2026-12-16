import { authFetch } from './client'

// Check only the requested image, not every image in a long document.
export async function verifyEquationImage(src: string, sha256: string, controller: AbortController) {
  const timeout = window.setTimeout(() => controller.abort(), 5000)
  try {
    const url = new URL(src, window.location.href)
    if (url.origin !== window.location.origin || url.pathname !== '/api/references/asset'
        || !/^[0-9a-f]{64}$/.test(sha256)) return false
    const response = await authFetch(url.pathname + url.search, {
      cache: 'no-store', redirect: 'error', signal: controller.signal,
    })
    const limit = 24 * 1024 * 1024
    if (!response.ok || !response.headers.get('content-type')?.startsWith('image/png')
        || Number(response.headers.get('content-length')) > limit) return false
    const bytes = await response.arrayBuffer()
    if (!bytes.byteLength || bytes.byteLength > limit) return false
    const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))
    return Array.from(digest, n => n.toString(16).padStart(2, '0')).join('') === sha256
  } catch {
    return false
  } finally {
    window.clearTimeout(timeout)
  }
}
