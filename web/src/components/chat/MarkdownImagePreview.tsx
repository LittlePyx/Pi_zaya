import { useState, type CSSProperties } from 'react'
import { createPortal } from 'react-dom'
import { useT } from '../../i18n'
import { useDialogFocus } from '../useDialogFocus'

type ImagePreviewMode = 'fit' | 'actual'
type ImagePreviewSize = { width: number; height: number }

// The zoom controls update only this portal, without rendering the article.
export function MarkdownImagePreview({ previewImage, onClose }: {
  previewImage: { src: string; alt: string }
  onClose: () => void
}) {
  const S = useT()
  const [imagePreviewMode, setImagePreviewMode] = useState<ImagePreviewMode>('fit')
  const [imagePreviewSize, setImagePreviewSize] = useState<ImagePreviewSize | null>(null)
  const previewDialog = useDialogFocus(true, onClose)
  const previewDevicePixelRatio = typeof window !== 'undefined' ? Math.max(1, window.devicePixelRatio || 1) : 1
  const actualPreviewStyle: CSSProperties | undefined = imagePreviewMode === 'actual' && imagePreviewSize
    ? {
      width: `${Math.max(1, Math.round(imagePreviewSize.width / previewDevicePixelRatio))}px`,
      height: 'auto',
      maxWidth: 'none',
      maxHeight: 'none',
    }
    : undefined
  const previewSizeLabel = imagePreviewSize
    ? `${imagePreviewSize.width} x ${imagePreviewSize.height}`
    : ''

  const imagePreviewNode = typeof document !== 'undefined'
    ? createPortal(
      <div
        {...previewDialog}
        className="kb-md-image-preview-backdrop"
        role="dialog"
        aria-modal="true"
        aria-label={previewImage.alt || (S.reader_expand_image || 'Image preview')}
        onClick={onClose}
      >
        <div className="kb-md-image-preview-shell" onClick={(event) => event.stopPropagation()}>
          <div className="kb-md-image-preview-bar">
            <span className="kb-md-image-preview-size">{previewSizeLabel}</span>
            <div className="kb-md-image-preview-toggle" role="group" aria-label={S.reader_image_zoom_mode || 'Image zoom mode'}>
              <button
                type="button"
                aria-pressed={imagePreviewMode === 'fit'}
                className={imagePreviewMode === 'fit' ? 'active' : undefined}
                onClick={() => setImagePreviewMode('fit')}
              >
                {S.reader_image_fit || 'Fit'}
              </button>
              <button
                type="button"
                aria-pressed={imagePreviewMode === 'actual'}
                className={imagePreviewMode === 'actual' ? 'active' : undefined}
                onClick={() => setImagePreviewMode('actual')}
              >
                {S.reader_image_actual || 'Actual'}
              </button>
            </div>
          </div>
          <button
            type="button"
            data-initial-focus
            className="kb-md-image-preview-close"
            onClick={onClose}
            aria-label={S.shelf_close || 'Close'}
          >
            &times;
          </button>
          <div className={`kb-md-image-preview-stage kb-md-image-preview-stage-${imagePreviewMode}`}>
            <img
              src={previewImage.src}
              alt={previewImage.alt || 'figure'}
              className="kb-md-image-preview-img"
              style={actualPreviewStyle}
              onLoad={(event) => {
                const img = event.currentTarget
                setImagePreviewSize({ width: img.naturalWidth, height: img.naturalHeight })
              }}
            />
          </div>
          {previewImage.alt ? <div className="kb-md-image-preview-caption">{previewImage.alt}</div> : null}
        </div>
      </div>,
      document.body,
    )
    : null
  return imagePreviewNode
}
