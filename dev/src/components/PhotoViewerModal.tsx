import type { ReactNode } from 'react'
import { AlertTriangle } from 'lucide-react'
import { formatItemSpecs, type Item } from '../types'
import { Modal } from './ui'

export interface PhotoViewerModalProps {
  mode: 'lightbox' | 'focus'
  open: boolean
  item: Item | null
  apiBase: string
  onClose: () => void
  sideContent?: ReactNode
}

export function PhotoViewerModal({
  mode,
  open,
  item,
  apiBase,
  onClose,
  sideContent,
}: PhotoViewerModalProps) {
  if (!open || !item) return null

  const isFocus = mode === 'focus'
  const specs = formatItemSpecs(item)
  const titleText = isFocus ? `Режим разбора очереди · ${item.file_name}` : item.file_name
  const title = (
    <span className="viewer-title-row">
      <span className="viewer-title-text">{titleText}</span>
      {item.is_ood && <span className="viewer-ood-tag">→ вне тематики (OOD)</span>}
    </span>
  )
  const subtitle = isFocus
    ? '1 — Проблема · 2 — В порядке · 3 — Отложить · ←/→ — Навигация · Esc — Выход'
    : `${item.file_path} · ${specs}`

  const photoStage = (
    <div className="lightbox-canvas">
      {item.validation_status === 'corrupt' ? (
        <div className="viewer-corrupt">
          <AlertTriangle size={34} />
          <span>Файл повреждён или не декодируется</span>
        </div>
      ) : (
        <img key={item.id} src={`${apiBase}/images/${item.id}/preview`} alt={item.file_name} />
      )}
    </div>
  )

  return (
    <Modal
      open={open}
      onClose={onClose}
      closeOnEsc={false}
      size="xl"
      viewer
      flush
      title={title}
      subtitle={subtitle}
      ariaLabel={isFocus ? 'Режим разбора очереди' : 'Просмотр изображения'}
    >
      {isFocus ? (
        <div className="focus-split">
          {photoStage}
          <div className="focus-side">{sideContent}</div>
        </div>
      ) : (
        photoStage
      )}
    </Modal>
  )
}
