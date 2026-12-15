import type { ReactNode } from 'react'

export interface TabOption<T extends string> {
  value: T
  label: ReactNode
  title?: string
  disabled?: boolean
}

export interface TabsProps<T extends string> {
  value: T
  onChange: (value: T) => void
  options: TabOption<T>[]
  size?: 'sm' | 'md'
  ariaLabel: string
  className?: string
}

export function Tabs<T extends string>({
  value,
  onChange,
  options,
  size = 'md',
  ariaLabel,
  className = '',
}: TabsProps<T>) {
  const classes = ['ui-tabs', size === 'sm' ? 'ui-tabs--sm' : '', className]
    .filter(Boolean)
    .join(' ')

  return (
    <div className={classes} role="tablist" aria-label={ariaLabel}>
      {options.map((opt) => {
        const active = opt.value === value
        return (
          <button
            key={opt.value}
            type="button"
            role="tab"
            aria-selected={active}
            title={opt.title}
            disabled={opt.disabled}
            className={`ui-tabs__item ${active ? 'is-active' : ''}`}
            onClick={() => onChange(opt.value)}
          >
            {opt.label}
          </button>
        )
      })}
    </div>
  )
}
