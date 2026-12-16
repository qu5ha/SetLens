import type { CSSProperties, ReactNode } from 'react'

export interface EmptyStateProps {
  icon?: ReactNode
  title: string
  description?: ReactNode
  action?: ReactNode
  subtle?: boolean
  className?: string
}

export function EmptyState({
  icon,
  title,
  description,
  action,
  subtle = false,
  className = '',
}: EmptyStateProps) {
  const classes = ['ui-empty', subtle ? 'ui-empty--subtle' : '', className]
    .filter(Boolean)
    .join(' ')

  return (
    <div className={classes}>
      {icon && <div className="ui-empty__icon">{icon}</div>}
      <h2 className="ui-empty__title">{title}</h2>
      {description && <p className="ui-empty__desc">{description}</p>}
      {action && <div className="ui-empty__action">{action}</div>}
    </div>
  )
}

export interface SkeletonProps {
  width?: string | number
  height?: string | number
  style?: CSSProperties
  className?: string
}

export function Skeleton({ width = '100%', height = 16, style, className = '' }: SkeletonProps) {
  return (
    <span
      className={`ui-skeleton ${className}`.trim()}
      aria-hidden="true"
      style={{ width, height, ...style }}
    />
  )
}
