import type { HTMLAttributes, ReactNode } from 'react'

export interface CardProps extends HTMLAttributes<HTMLDivElement> {
  title?: string
  description?: string
  action?: ReactNode
  density?: 'compact' | 'default' | 'spacious'
  children?: ReactNode
}

export function Card({
  title,
  description,
  action,
  density = 'default',
  className = '',
  children,
  ...rest
}: CardProps) {
  const classes = [
    'ui-card',
    density === 'compact' ? 'ui-card--compact' : '',
    density === 'spacious' ? 'ui-card--spacious' : '',
    className,
  ]
    .filter(Boolean)
    .join(' ')

  return (
    <div className={classes} {...rest}>
      {(title || description || action) && (
        <div className="ui-card__head">
          <div>
            {title && <h3 className="ui-card__title">{title}</h3>}
            {description && <p className="ui-card__desc">{description}</p>}
          </div>
          {action}
        </div>
      )}
      {children}
    </div>
  )
}
