export type Project = {
  id: string
  name: string
  dataset_path: string | null
  image_count: number
  run_count: number
  pending_reviews: number
}

export type DetectorDetail = {
  detector_name: string
  score: number
  reason: string
  metadata: Record<string, unknown>
}

export type DetectorModule = {
  id: string
  name: string
  description: string
}

export type Item = {
  id: number
  file_name: string
  file_path: string
  class_name: string
  validation_status: string
  risk: number | null
  detectors: string | null
  reasons: string | null
  reasons_list?: string[]
  detections_detail?: DetectorDetail[]
  predicted_label?: string | null
  predicted_prob?: number | null
  given_prob?: number | null
  self_confidence?: number | null
  is_ood?: boolean
  ood_score?: number | null
  ood_z_global?: number | null
  ood_z_class?: number | null
  review_status: string | null
  review_reason: string | null
  review_comment?: string | null
  width: number | null
  height: number | null
  size: number | null
}

export const fmtSize = (bytes: number | null | undefined): string => {
  if (!bytes) return '—'
  if (bytes < 1024) return `${bytes} Б`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} КБ`
  return `${(bytes / (1024 * 1024)).toFixed(2)} МБ`
}

export const hasImageDims = (item: Pick<Item, 'width' | 'height'>): boolean =>
  Boolean(item.width && item.height && item.width > 0 && item.height > 0)

export const formatItemSpecs = (item: Pick<Item, 'width' | 'height' | 'size'>): string => {
  const parts: string[] = []
  if (hasImageDims(item)) {
    parts.push(`${item.width}×${item.height} px`)
  }
  const sizeStr = fmtSize(item.size)
  if (sizeStr !== '—' || !parts.length) {
    parts.push(sizeStr)
  }
  return parts.join(' · ')
}
