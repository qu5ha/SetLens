import type { HTMLAttributes, ReactNode } from 'react'

export type BadgeTone = 'neutral' | 'accent' | 'ok' | 'warn' | 'danger'

export interface BadgeProps extends HTMLAttributes<HTMLSpanElement> {
  tone?: BadgeTone
  pill?: boolean
  mono?: boolean
  children: ReactNode
}

export function Badge({
  tone = 'neutral',
  pill = false,
  mono = false,
  className = '',
  children,
  ...rest
}: BadgeProps) {
  const classes = [
    'ui-badge',
    tone !== 'neutral' ? `ui-badge--${tone}` : '',
    pill ? 'ui-badge--pill' : '',
    mono ? 'ui-badge--mono' : '',
    className,
  ]
    .filter(Boolean)
    .join(' ')

  return (
    <span className={classes} {...rest}>
      {children}
    </span>
  )
}
