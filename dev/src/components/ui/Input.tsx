import type {
  InputHTMLAttributes,
  ReactNode,
  SelectHTMLAttributes,
  TextareaHTMLAttributes,
} from 'react'

export interface FieldProps {
  label: string
  htmlFor?: string
  hint?: string
  error?: string
  className?: string
  children: ReactNode
}

export function Field({ label, htmlFor, hint, error, className = '', children }: FieldProps) {
  return (
    <div className={`ui-field ${className}`.trim()}>
      <label className="ui-field__label" htmlFor={htmlFor}>
        {label}
      </label>
      {children}
      {error ? (
        <span className="ui-field__error" role="alert">
          {error}
        </span>
      ) : (
        hint && <span className="ui-field__hint">{hint}</span>
      )}
    </div>
  )
}

export interface InputProps extends InputHTMLAttributes<HTMLInputElement> {
  compact?: boolean
  mono?: boolean
  hasError?: boolean
}

export function Input({
  compact = false,
  mono = false,
  hasError = false,
  className = '',
  ...rest
}: InputProps) {
  const classes = [
    'ui-input',
    compact ? 'ui-input--sm' : '',
    mono ? 'ui-input--mono' : '',
    hasError ? 'ui-input--error' : '',
    className,
  ]
    .filter(Boolean)
    .join(' ')

  return <input className={classes} aria-invalid={hasError || undefined} {...rest} />
}

export interface SelectProps extends SelectHTMLAttributes<HTMLSelectElement> {
  compact?: boolean
  hasError?: boolean
}

export function Select({
  compact = false,
  hasError = false,
  className = '',
  children,
  ...rest
}: SelectProps) {
  const classes = [
    'ui-select',
    compact ? 'ui-select--sm' : '',
    hasError ? 'ui-select--error' : '',
    className,
  ]
    .filter(Boolean)
    .join(' ')

  return (
    <select className={classes} aria-invalid={hasError || undefined} {...rest}>
      {children}
    </select>
  )
}

export interface TextareaProps extends TextareaHTMLAttributes<HTMLTextAreaElement> {
  hasError?: boolean
}

export function Textarea({ hasError = false, className = '', ...rest }: TextareaProps) {
  const classes = ['ui-textarea', hasError ? 'ui-textarea--error' : '', className]
    .filter(Boolean)
    .join(' ')

  return <textarea className={classes} aria-invalid={hasError || undefined} {...rest} />
}
