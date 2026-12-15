import { useEffect, type ReactNode } from 'react'
import { X } from 'lucide-react'

export type ModalSize = 'sm' | 'md' | 'lg' | 'xl'

export interface ModalProps {
  open: boolean
  onClose: () => void
  title: ReactNode
  subtitle?: ReactNode
  ariaLabel?: string
  size?: ModalSize
  viewer?: boolean
  flush?: boolean
  closeOnEsc?: boolean
  footer?: ReactNode
  children: ReactNode
}

export function Modal({
  open,
  onClose,
  title,
  subtitle,
  ariaLabel,
  size = 'md',
  viewer = false,
  flush = false,
  closeOnEsc = true,
  footer,
  children,
}: ModalProps) {
  useEffect(() => {
    if (!open || !closeOnEsc) return
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.stopPropagation()
        onClose()
      }
    }
    window.addEventListener('keydown', handleKey)
    return () => window.removeEventListener('keydown', handleKey)
  }, [open, closeOnEsc, onClose])

  if (!open) return null

  const boxClasses = [
    'ui-modal',
    `ui-modal--${size}`,
    viewer ? 'ui-modal--viewer' : '',
    flush ? 'ui-modal--flush' : '',
  ]
    .filter(Boolean)
    .join(' ')

  return (
    <div
      className="ui-modal-backdrop"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose()
      }}
    >
      <div
        className={boxClasses}
        role="dialog"
        aria-modal="true"
        aria-label={ariaLabel || (typeof title === 'string' ? title : 'Диалоговое окно')}
      >
        <div className="ui-modal__head">
          <div style={{ minWidth: 0 }}>
            <h2 className="ui-modal__title">{title}</h2>
            {subtitle && <div className="ui-modal__subtitle">{subtitle}</div>}
          </div>
          <button
            type="button"
            className="ui-btn ui-btn--icon ui-btn--md ui-modal__close"
            onClick={onClose}
            aria-label="Закрыть окно"
          >
            <X size={16} />
          </button>
        </div>

        <div className="ui-modal__body">{children}</div>

        {footer && <div className="ui-modal__footer">{footer}</div>}
      </div>
    </div>
  )
}
