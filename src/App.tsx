import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  AlertTriangle,
  Archive,
  ArrowDownToLine,
  ArrowLeft,
  ArrowRight,
  Check,
  CheckCheck,
  ChevronDown,
  Clock3,
  FileBarChart,
  FileText,
  FolderOpen,
  Grid2x2,
  Image as ImageIcon,
  Layers3,
  List,
  LoaderCircle,
  Maximize2,
  Mic,
  Play,
  Plus,
  RefreshCw,
  Search,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Square,
  Trash2,
  X,
  ZoomIn,
} from 'lucide-react'
import {
  Badge,
  Button,
  Card,
  EmptyState,
  Field,
  Input,
  Select,
  Skeleton,
  Tabs,
  Textarea,
  type BadgeTone,
} from './components/ui'

const API_ROOT =
  import.meta.env.VITE_API_URL ||
  (window.location.port === '5173' ? 'http://127.0.0.1:8000' : '')
const API = `${API_ROOT.replace(/\/$/, '')}/api`

type Modality = 'images' | 'text' | 'audio'
type SmartView =
  | 'flagged'
  | 'pending'
  | 'confirmed'
  | 'rejected'
  | 'control'
  | 'integrity'
  | 'all'
type ViewMode = 'grid' | 'table'
type InspectorTab = 'item' | 'summary'
type SortKey = 'risk' | 'name' | 'class' | 'status'

type Project = {
  id: string
  name: string
  dataset_path: string | null
  image_count: number
  run_count: number
  pending_reviews: number
}

type DetectorDetail = {
  detector_name: string
  score: number
  reason: string
  metadata: Record<string, any>
}

type Item = {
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
  review_status: string | null
  review_reason: string | null
  review_comment?: string | null
  width: number | null
  height: number | null
  size: number | null
}

declare global {
  interface Window {
    pywebview?: {
      api?: {
        pick_folder?: () => Promise<string | null>
        save_export?: (
          projectId: string,
          kind: string
        ) => Promise<{ saved: boolean; path?: string; error?: string }>
      }
    }
  }
}

const DETECTOR_LABELS: Record<string, string> = {
  integrity: 'Повреждение файла (Pillow)',
  label_quality: 'Подмена меток (Cleanlab)',
  visual_anomaly: 'Визуальная аномалия',
  duplicates: 'Дубликат (SHA-256)',
  spectral: 'Спектральный анализ',
}

const STATUS_LABELS: Record<string, string> = {
  valid: 'Чистый',
  duplicate: 'Дубликат',
  corrupt: 'Повреждён',
  pending: 'Ждёт решения',
  confirmed: 'Проблема',
  rejected: 'В порядке',
  deferred: 'Отложено',
  completed: 'Завершён',
  running: 'Выполняется',
  cancelled: 'Отменён',
  failed: 'Ошибка',
}

async function api<T = any>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(API + path, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
  })
  if (!response.ok) {
    let msg = response.statusText
    try {
      msg = (await response.json()).detail || msg
    } catch {}
    throw new Error(msg)
  }
  return response.json()
}

const fmt = (n: number | undefined | null) => new Intl.NumberFormat('ru-RU').format(n || 0)
const fmtSize = (bytes: number | null | undefined) => {
  if (!bytes) return '—'
  if (bytes < 1024) return `${bytes} Б`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} КБ`
  return `${(bytes / (1024 * 1024)).toFixed(2)} МБ`
}
const detName = (id: string) => DETECTOR_LABELS[id] || id
const riskTier = (r: number | null | undefined) =>
  r == null ? 'none' : r >= 0.75 ? 'high' : r >= 0.45 ? 'mid' : 'low'
const statusTone = (status: string | null | undefined): BadgeTone => {
  if (status === 'confirmed' || status === 'valid' || status === 'completed') return 'ok'
  if (status === 'pending' || status === 'running' || status === 'deferred') return 'warn'
  if (status === 'corrupt' || status === 'failed') return 'danger'
  return 'neutral'
}

export default function App() {
  const [modality, setModality] = useState<Modality>('images')
  const [projects, setProjects] = useState<Project[]>([])
  const [project, setProject] = useState<Project | null>(null)
  const [summary, setSummary] = useState<any>(null)
  const [items, setItems] = useState<Item[]>([])
  const [controlItems, setControlItems] = useState<Item[]>([])
  const [controlMeta, setControlMeta] = useState({ total_unflagged: 0, seed: 42 })
  const [runs, setRuns] = useState<any[]>([])
  const [modules, setModules] = useState<any[]>([])
  const [health, setHealth] = useState<any>(null)

  // Workspace view & filter state
  const [smartView, setSmartView] = useState<SmartView>('flagged')
  const [viewMode, setViewMode] = useState<ViewMode>('grid')
  const [inspTab, setInspTab] = useState<InspectorTab>('item')
  const [query, setQuery] = useState('')
  const [classFilter, setClassFilter] = useState('all')
  const [detectorFilter, setDetectorFilter] = useState('all')
  const [riskFilter, setRiskFilter] = useState<'all' | 'high' | 'mid'>('all')
  const [sortBy, setSortBy] = useState<SortKey>('risk')
  const [pageIdx, setPageIdx] = useState(0)

  // Selected item stays right on the same screen (NO forced tab jump!)
  const [selectedId, setSelectedId] = useState<number | null>(null)
  const [rejecting, setRejecting] = useState(false)
  const [rejectWhy, setRejectWhy] = useState('')
  const [rejectComment, setRejectComment] = useState('')

  // Overlays & popovers
  const [newModal, setNewModal] = useState(false)
  const [newName, setNewName] = useState('')
  const [newPath, setNewPath] = useState('')
  const [paramsModal, setParamsModal] = useState(false)
  const [exportOpen, setExportOpen] = useState(false)
  const [lightboxItem, setLightboxItem] = useState<Item | null>(null)
  const [focusMode, setFocusMode] = useState(false)

  // Analysis parameters & live job state
  const [datasetPath, setDatasetPath] = useState('')
  const [detectors, setDetectors] = useState<string[]>([
    'label_quality',
    'visual_anomaly',
    'duplicates',
  ])
  const [contamination, setContamination] = useState(5)
  const [cvFolds, setCvFolds] = useState(5)
  const [scanning, setScanning] = useState(false)
  const [loadingProjects, setLoadingProjects] = useState(true)
  const [loadingProject, setLoadingProject] = useState(false)
  const [savingReview, setSavingReview] = useState(false)
  const [creatingProject, setCreatingProject] = useState(false)
  const [job, setJob] = useState<any>(null)
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')
  const [hasDesktopBridge, setHasDesktopBridge] = useState(false)

  useEffect(() => {
    const checkBridge = () => {
      if (window.pywebview?.api?.pick_folder) setHasDesktopBridge(true)
    }
    checkBridge()
    window.addEventListener('pywebviewready', checkBridge)
    return () => window.removeEventListener('pywebviewready', checkBridge)
  }, [])

  const loadProjects = useCallback(async () => {
    try {
      const p = await api<Project[]>('/projects')
      setProjects(p)
      setProject((old) => (old ? p.find((x) => x.id === old.id) || p[0] || null : p[0] || null))
    } finally {
      setLoadingProjects(false)
    }
  }, [])

  const loadControlSample = useCallback(async (pid: string, seed = 42) => {
    try {
      const res = await api<{ total_unflagged: number; seed: number; items: Item[] }>(
        `/projects/${pid}/control-sample?size=16&seed=${seed}`
      )
      setControlItems(res.items || [])
      setControlMeta({ total_unflagged: res.total_unflagged || 0, seed: res.seed || seed })
    } catch {}
  }, [])

  const loadProject = useCallback(
    async (p: Project) => {
      setProject(p)
      setLoadingProject(true)
      try {
        const [s, im, rr, mm] = await Promise.all([
          api(`/projects/${p.id}/summary`),
          api<Item[]>(`/projects/${p.id}/images?limit=5000`),
          api(`/projects/${p.id}/runs`),
          api(`/projects/${p.id}/modules`),
        ])
        setSummary(s)
        setItems(im)
        setRuns(rr)
        setModules(mm)
        setDatasetPath(p.dataset_path || '')
        loadControlSample(p.id, 42)
      } finally {
        setLoadingProject(false)
      }
    },
    [loadControlSample]
  )

  useEffect(() => {
    api('/health')
      .then(setHealth)
      .catch((e) => setError(`Локальная служба недоступна: ${e.message}`))
    loadProjects().catch((e) => setError(e.message))
  }, [loadProjects])

  useEffect(() => {
    if (project) {
      loadProject(project).catch((e) => setError(e.message))
    }
  }, [project?.id])

  // Background analysis polling
  useEffect(() => {
    if (job?.id && ['queued', 'running', 'cancelling'].includes(job.status)) {
      const timer = setInterval(
        () =>
          api(`/runs/${job.id}`)
            .then((j: any) => {
              setJob(j)
              if (['completed', 'failed', 'cancelled'].includes(j.status)) {
                clearInterval(timer)
                loadProjects().then(() => project && loadProject(project))
                if (j.status === 'completed') {
                  setSmartView('flagged')
                  setMessage(
                    `Проверка завершена · обработано ${fmt(j.processed_count)}, сигналов ${fmt(j.findings_count)}`
                  )
                } else if (j.status === 'cancelled') {
                  setMessage('Проверка остановлена.')
                } else {
                  setError(`Ошибка анализа: ${j.error}`)
                }
              }
            })
            .catch(() => {}),
        650
      )
      return () => clearInterval(timer)
    }
  }, [job?.id, job?.status])

  useEffect(() => {
    if (message || error) {
      const id = setTimeout(() => {
        setMessage('')
        setError('')
      }, 5000)
      return () => clearTimeout(id)
    }
  }, [message, error])

  // Reset pagination when filters change
  useEffect(() => {
    setPageIdx(0)
  }, [smartView, query, classFilter, detectorFilter, riskFilter, sortBy])

  // Reset inline reject state when selection changes
  useEffect(() => {
    setRejecting(false)
    setRejectWhy('')
    setRejectComment('')
  }, [selectedId])

  // Counts for left library rail
  const counts = useMemo(() => {
    let flagged = 0
    let pending = 0
    let confirmed = 0
    let rejected = 0
    let integrity = 0
    let high = 0
    let mid = 0
    let low = 0
    const dets: Record<string, number> = {}
    for (const i of items) {
      if (i.risk != null || i.validation_status !== 'valid') flagged++
      if (i.review_status === 'pending') pending++
      if (i.review_status === 'confirmed') confirmed++
      if (i.review_status === 'rejected') rejected++
      if (i.validation_status === 'corrupt' || i.validation_status === 'duplicate') integrity++
      if (i.risk != null) {
        if (i.risk >= 0.75) high++
        else if (i.risk >= 0.45) mid++
        else low++
      }
      if (i.detectors) {
        for (const d of i.detectors.split(',').filter(Boolean)) {
          dets[d] = (dets[d] || 0) + 1
        }
      }
    }
    return { flagged, pending, confirmed, rejected, integrity, high, mid, low, dets }
  }, [items])

  const filteredItems = useMemo(() => {
    const base = smartView === 'control' ? controlItems : items
    const q = query.trim().toLowerCase()
    const list = base.filter((i) => {
      if (smartView === 'flagged' && i.risk == null && i.validation_status === 'valid') return false
      if (smartView === 'pending' && i.review_status !== 'pending') return false
      if (smartView === 'confirmed' && i.review_status !== 'confirmed') return false
      if (smartView === 'rejected' && i.review_status !== 'rejected') return false
      if (
        smartView === 'integrity' &&
        i.validation_status !== 'corrupt' &&
        i.validation_status !== 'duplicate'
      )
        return false
      if (classFilter !== 'all' && i.class_name !== classFilter) return false
      if (detectorFilter !== 'all' && !i.detectors?.split(',').includes(detectorFilter)) return false
      if (riskFilter === 'high' && (i.risk == null || i.risk < 0.75)) return false
      if (riskFilter === 'mid' && (i.risk == null || i.risk < 0.45 || i.risk >= 0.75)) return false
      if (q) {
        const hay =
          `${i.file_name} ${i.file_path} ${i.class_name} ${i.predicted_label || ''} ${i.reasons || ''}`.toLowerCase()
        if (!hay.includes(q)) return false
      }
      return true
    })

    const sorted = [...list]
    sorted.sort((a, b) => {
      if (sortBy === 'risk') {
        const dr = (b.risk ?? -1) - (a.risk ?? -1)
        return dr !== 0 ? dr : a.file_name.localeCompare(b.file_name, 'ru')
      }
      if (sortBy === 'name') return a.file_name.localeCompare(b.file_name, 'ru')
      if (sortBy === 'class') return a.class_name.localeCompare(b.class_name, 'ru')
      const sa = a.review_status || a.validation_status || ''
      const sb = b.review_status || b.validation_status || ''
      return sa.localeCompare(sb, 'ru')
    })
    return sorted
  }, [items, controlItems, smartView, query, classFilter, detectorFilter, riskFilter, sortBy])

  // Auto-select first visible item when selection is missing from current list
  const selectedIndex = useMemo(() => {
    if (!filteredItems.length) return -1
    if (selectedId != null) {
      const idx = filteredItems.findIndex((i) => i.id === selectedId)
      if (idx >= 0) return idx
    }
    return 0
  }, [filteredItems, selectedId])

  const activeItem: Item | null = selectedIndex >= 0 ? filteredItems[selectedIndex] : null

  const stepSelection = useCallback(
    (delta: number) => {
      if (!filteredItems.length) return
      const nextIdx = (Math.max(0, selectedIndex) + delta + filteredItems.length) % filteredItems.length
      setSelectedId(filteredItems[nextIdx].id)
      setInspTab('item')
    },
    [filteredItems, selectedIndex]
  )

  const submitReview = useCallback(
    async (item: Item, status: string, reason?: string, comment?: string) => {
      if (!project || savingReview) return
      setSavingReview(true)
      try {
        // Remember next item in current list so review flow feels effortless
        const curIdx = filteredItems.findIndex((x) => x.id === item.id)
        const nextCandidate =
          curIdx >= 0 && filteredItems.length > 1
            ? filteredItems[(curIdx + 1) % filteredItems.length].id
            : null

        await api(`/images/${item.id}/review`, {
          method: 'POST',
          body: JSON.stringify({ status, reason: reason || null, comment: comment || null }),
        })
        await loadProject(project)
        if (nextCandidate != null) setSelectedId(nextCandidate)
        setRejecting(false)
        setMessage(
          status === 'confirmed'
            ? 'Помечено как проблема'
            : status === 'rejected'
              ? 'Сигнал отклонён'
              : 'Отложено на позже'
        )
      } catch (e: any) {
        setError(e.message)
      } finally {
        setSavingReview(false)
      }
    },
    [project, savingReview, filteredItems, loadProject]
  )

  // Keyboard shortcuts across Workspace & Focus Mode
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        if (lightboxItem) {
          setLightboxItem(null)
          return
        }
        if (focusMode) {
          setFocusMode(false)
          return
        }
        if (newModal) setNewModal(false)
        if (paramsModal) setParamsModal(false)
        if (exportOpen) setExportOpen(false)
        return
      }
      if (modality !== 'images' || newModal || paramsModal) return
      const tag = (e.target as HTMLElement)?.tagName
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return
      if (!activeItem) return

      if (e.key === 'ArrowRight' || e.key === 'ArrowDown') {
        e.preventDefault()
        stepSelection(1)
      } else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') {
        e.preventDefault()
        stepSelection(-1)
      } else if (e.key === ' ' && !rejecting) {
        e.preventDefault()
        if (activeItem.validation_status !== 'corrupt') {
          setLightboxItem((cur) => (cur ? null : activeItem))
        }
      } else if (e.key === '1' && !rejecting) {
        e.preventDefault()
        submitReview(activeItem, 'confirmed')
      } else if (e.key === '2' && !rejecting) {
        e.preventDefault()
        setInspTab('item')
        setRejecting(true)
      } else if (e.key === '3' && !rejecting) {
        e.preventDefault()
        submitReview(activeItem, 'deferred')
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [
    modality,
    activeItem,
    rejecting,
    lightboxItem,
    focusMode,
    newModal,
    paramsModal,
    exportOpen,
    stepSelection,
    submitReview,
  ])

  const isRunning = scanning || (job && ['queued', 'running', 'cancelling'].includes(job.status))

  // Unified 1-CLICK Scan + Analyze workflow (UX02)!
  async function runOneClickCheck(explicitPath?: string, targetProj?: Project) {
    const activeProj = targetProj || project
    if (!activeProj) return
    const pathToUse = (explicitPath ?? datasetPath).trim()
    if (!pathToUse) {
      setError('Укажите путь к папке датасета')
      return
    }
    setScanning(true)
    setError('')
    try {
      if (pathToUse !== (activeProj.dataset_path || '')) {
        await api<Project>(`/projects/${activeProj.id}`, {
          method: 'PATCH',
          body: JSON.stringify({ name: activeProj.name, dataset_path: pathToUse }),
        })
        setDatasetPath(pathToUse)
      }
      const scanRes = await api<any>(`/projects/${activeProj.id}/scan`, { method: 'POST' })
      await loadProjects()
      await loadProject({ ...activeProj, dataset_path: pathToUse })
      if ((scanRes.valid || 0) < 2) {
        setMessage(
          `Сканирование завершено (${fmt(scanRes.total)} файлов), но для ML-анализа нужно минимум 2 валидных изображения.`
        )
        return
      }
      const j = await api<any>(`/projects/${activeProj.id}/analyze`, {
        method: 'POST',
        body: JSON.stringify({
          detectors,
          contamination: contamination / 100,
          cv_folds: cvFolds,
        }),
      })
      setJob(j)
    } catch (e: any) {
      setError(e.message)
    } finally {
      setScanning(false)
    }
  }

  async function pickFolderAndCheck(autoRun: boolean) {
    const picker = window.pywebview?.api?.pick_folder
    if (!picker) return
    try {
      const chosen = await picker()
      if (!chosen) return
      setDatasetPath(chosen)
      if (autoRun && project) {
        await runOneClickCheck(chosen)
      }
    } catch (e: any) {
      setError(`Не удалось выбрать папку: ${e.message}`)
    }
  }

  async function cancelRun() {
    if (!job?.id) return
    try {
      await api(`/runs/${job.id}/cancel`, { method: 'POST' })
      setJob((old: any) => (old ? { ...old, status: 'cancelling', stage: 'Остановка…' } : old))
    } catch (e: any) {
      setError(e.message)
    }
  }

  async function createProject() {
    if (!newName.trim() || creatingProject) return
    const chosenPath = newPath.trim()
    setCreatingProject(true)
    try {
      const p = await api<Project>('/projects', {
        method: 'POST',
        body: JSON.stringify({ name: newName.trim(), dataset_path: chosenPath || null }),
      })
      setProjects((x) => [p, ...x])
      setProject(p)
      setDatasetPath(p.dataset_path || '')
      setNewModal(false)
      setNewName('')
      setNewPath('')
      if (chosenPath) {
        await runOneClickCheck(chosenPath, p)
      } else {
        setMessage('Проект создан')
      }
    } catch (e: any) {
      setError(e.message)
    } finally {
      setCreatingProject(false)
    }
  }

  async function removeProject() {
    if (!project) return
    if (
      !confirm(
        `Удалить проект «${project.name}»? Результаты анализа удалятся, исходные файлы на диске не затрагиваются.`
      )
    )
      return
    try {
      await api(`/projects/${project.id}`, { method: 'DELETE' })
      setParamsModal(false)
      setProject(null)
      setSummary(null)
      setItems([])
      await loadProjects()
      setMessage('Проект удалён')
    } catch (e: any) {
      setError(e.message)
    }
  }

  async function download(kind: string) {
    if (!project) return
    setExportOpen(false)
    const desktopSave = window.pywebview?.api?.save_export
    if (desktopSave) {
      try {
        const res = await desktopSave(project.id, kind)
        if (res?.saved && res.path) setMessage(`Сохранено: ${res.path}`)
        else if (res?.error) setError(res.error)
      } catch (e: any) {
        setError(e.message)
      }
      return
    }
    window.open(`${API}/projects/${project.id}/${kind}`, '_blank')
  }

  const toggleDetector = (id: string) =>
    setDetectors((old) => (old.includes(id) ? old.filter((x) => x !== id) : [...old, id]))

  const classesList = useMemo(() => {
    const entries = Object.entries(summary?.class_counts || {}) as [string, number][]
    entries.sort((a, b) => Number(b[1]) - Number(a[1]))
    const maxVal = entries.length ? Math.max(...entries.map((e) => Number(e[1]))) : 1
    return entries.map(([name, count]) => ({ name, count: Number(count), pct: (Number(count) / maxVal) * 100 }))
  }, [summary])

  const pageSize = 60
  const totalPages = Math.max(1, Math.ceil(filteredItems.length / pageSize))
  const safePage = Math.min(pageIdx, totalPages - 1)
  const visibleItems = filteredItems.slice(safePage * pageSize, (safePage + 1) * pageSize)

  const hasDataset = (summary?.images?.total || 0) > 0
  const activeFilters: { key: string; label: string; clear: () => void }[] = []
  if (query.trim()) activeFilters.push({ key: 'q', label: `Поиск: «${query.trim()}»`, clear: () => setQuery('') })
  if (classFilter !== 'all')
    activeFilters.push({ key: 'c', label: `Класс: ${classFilter}`, clear: () => setClassFilter('all') })
  if (detectorFilter !== 'all')
    activeFilters.push({
      key: 'd',
      label: `Метод: ${detName(detectorFilter)}`,
      clear: () => setDetectorFilter('all'),
    })
  if (riskFilter !== 'all')
    activeFilters.push({
      key: 'r',
      label: riskFilter === 'high' ? 'Риск ≥ 75%' : 'Риск 45–74%',
      clear: () => setRiskFilter('all'),
    })

  const clearFilters = () => {
    setQuery('')
    setClassFilter('all')
    setDetectorFilter('all')
    setRiskFilter('all')
  }

  const renderInspectorDetails = (item: Item, inFocus = false) => {
    const tier = riskTier(item.risk)
    const pct = item.risk != null ? Math.round(item.risk * 100) : null
    return (
      <>
        {!inFocus && (
          <div
            className="insp-preview"
            onClick={() => item.validation_status !== 'corrupt' && setLightboxItem(item)}
            title="Нажмите или Space для увеличения"
          >
            {item.validation_status === 'corrupt' ? (
              <div className="tile-corrupt">
                <AlertTriangle size={28} />
                <span>Не удалось декодировать файл</span>
              </div>
            ) : (
              <>
                <img
                  key={item.id}
                  src={`${API}/images/${item.id}/preview`}
                  alt={item.file_name}
                />
                <span className="insp-zoom-pill">
                  <ZoomIn size={12} /> Space
                </span>
              </>
            )}
          </div>
        )}

        <Card density="compact" className="insp-section">
          <div className="insp-head">
            <div style={{ minWidth: 0 }}>
              <h3>{item.file_name}</h3>
              <div className="insp-path" title={item.file_path}>
                {item.file_path}
              </div>
              <div className="insp-specs">
                <span>
                  {item.width || '?'}×{item.height || '?'} px
                </span>
                <span>·</span>
                <span>{fmtSize(item.size)}</span>
              </div>
            </div>
            <div className="insp-step">
              <Button
                variant="icon"
                size="sm"
                onClick={() => stepSelection(-1)}
                title="Предыдущее (←)"
                aria-label="Предыдущее изображение"
              >
                <ArrowLeft size={13} />
              </Button>
              <span>
                {selectedIndex + 1}/{filteredItems.length}
              </span>
              <Button
                variant="icon"
                size="sm"
                onClick={() => stepSelection(1)}
                title="Следующее (→)"
                aria-label="Следующее изображение"
              >
                <ArrowRight size={13} />
              </Button>
            </div>
          </div>

          <div className="diff-box">
            <div className="diff-col">
              <span>Метка в датасете</span>
              <b>
                {item.class_name}
                {item.given_prob != null ? ` (${Math.round(item.given_prob * 100)}%)` : ''}
              </b>
            </div>
            <ArrowRight size={14} className="diff-arrow" aria-hidden="true" />
            <div
              className={`diff-col ${
                item.predicted_label && item.predicted_label !== item.class_name ? 'pred' : ''
              }`}
            >
              <span>Прогноз модели (OOF)</span>
              <b>
                {item.predicted_label
                  ? `${item.predicted_label} (${Math.round((item.predicted_prob || 0) * 100)}%)`
                  : 'Совпадает / нет'}
              </b>
            </div>
          </div>

          <div className="risk-row">
            <span>
              Риск:{' '}
              {pct != null ? (
                <span className={`risk-meter ${tier}`}>
                  <span className="risk-meter-track">
                    <i style={{ width: `${pct}%` }} />
                  </span>
                  {pct}%
                </span>
              ) : (
                <span className="risk-none">нет</span>
              )}
            </span>
            <Badge tone={statusTone(item.review_status || item.validation_status)}>
              {STATUS_LABELS[item.review_status || item.validation_status] ||
                item.review_status ||
                item.validation_status}
            </Badge>
          </div>
        </Card>

        <div className="signal-list">
          {item.detections_detail && item.detections_detail.length > 0 ? (
            item.detections_detail.map((d, idx) => (
              <div className="signal-card" key={`${d.detector_name}-${idx}`}>
                <div className="signal-card-head">
                  <span>{detName(d.detector_name)}</span>
                  <span>{Math.round((d.score || 0) * 100)}%</span>
                </div>
                <div>{d.reason}</div>
              </div>
            ))
          ) : (
            <div className="signal-card neutral">
              {item.validation_status === 'corrupt'
                ? 'Файл повреждён или имеет некорректный заголовок — изолирован при сканировании.'
                : smartView === 'control'
                  ? 'Контрольный пример: детекторы не нашли нарушений. Проверьте визуально на скрытые пропуски.'
                  : 'Нарушений по выбранным детекторам не зафиксировано.'}
            </div>
          )}
        </div>

        {item.review_reason && (
          <div className="signal-card neutral">
            <b>Решение аудитора:</b> {item.review_reason}
            {item.review_comment ? ` — ${item.review_comment}` : ''}
          </div>
        )}

        <Card density="compact">
          {!rejecting ? (
            <div className="verdict-box">
              <div className="verdict-row">
                <button
                  type="button"
                  disabled={savingReview}
                  className={`verdict-btn yes ${item.review_status === 'confirmed' ? 'chosen' : ''}`}
                  onClick={() => submitReview(item, 'confirmed')}
                >
                  <Check size={14} /> Проблема <kbd>1</kbd>
                </button>
                <button
                  type="button"
                  disabled={savingReview}
                  className={`verdict-btn no ${item.review_status === 'rejected' ? 'chosen' : ''}`}
                  onClick={() => setRejecting(true)}
                >
                  <X size={14} /> В порядке <kbd>2</kbd>
                </button>
              </div>
              <button
                type="button"
                disabled={savingReview}
                className={`verdict-btn defer ${item.review_status === 'deferred' ? 'chosen' : ''}`}
                onClick={() => submitReview(item, 'deferred')}
              >
                <Clock3 size={13} /> Отложить на позже <kbd>3</kbd>
              </button>
            </div>
          ) : (
            <div className="reject-inline">
              <Field label="Почему сигнал ложный?" htmlFor="reject-reason-select">
                <Select
                  id="reject-reason-select"
                  compact
                  autoFocus
                  value={rejectWhy}
                  onChange={(e) => setRejectWhy(e.target.value)}
                >
                  <option value="">Выберите причину…</option>
                  <option value="Метка соответствует изображению">Метка соответствует изображению</option>
                  <option value="Редкий, но допустимый пример">Редкий, но допустимый пример</option>
                  <option value="Изображение корректное">Изображение корректное</option>
                  <option value="Другая причина">Другая причина</option>
                </Select>
              </Field>
              {rejectWhy === 'Другая причина' && (
                <Field label="Комментарий" htmlFor="reject-comment-input">
                  <Textarea
                    id="reject-comment-input"
                    rows={2}
                    value={rejectComment}
                    onChange={(e) => setRejectComment(e.target.value)}
                    placeholder="Короткое пояснение решения…"
                  />
                </Field>
              )}
              <div className="reject-inline-actions">
                <Button variant="secondary" size="sm" onClick={() => setRejecting(false)}>
                  Отмена
                </Button>
                <Button
                  variant="primary"
                  size="sm"
                  loading={savingReview}
                  disabled={!rejectWhy || (rejectWhy === 'Другая причина' && !rejectComment.trim())}
                  onClick={() => submitReview(item, 'rejected', rejectWhy, rejectComment)}
                >
                  Сохранить
                </Button>
              </div>
            </div>
          )}
        </Card>
      </>
    )
  }

  return (
    <div className="studio" onClick={() => exportOpen && setExportOpen(false)}>
      {/* ==================== TOP STUDIO BAR ==================== */}
      <header className="top-bar">
        <div className="bar-left">
          <div className="logo-lockup">
            <div className="logo-icon">
              <img src="/setlens-mark.svg" alt="" aria-hidden="true" />
            </div>
            <strong>SetLens</strong>
          </div>

          {/* Modality switcher (M01) */}
          <Tabs
            ariaLabel="Тип данных"
            value={modality}
            onChange={setModality}
            options={[
              {
                value: 'images',
                label: (
                  <>
                    <ImageIcon size={14} /> Изображения
                  </>
                ),
              },
              {
                value: 'text',
                label: (
                  <>
                    <FileText size={14} /> Текст <span className="soon-tag">скоро</span>
                  </>
                ),
              },
              {
                value: 'audio',
                label: (
                  <>
                    <Mic size={14} /> Аудио <span className="soon-tag">скоро</span>
                  </>
                ),
              },
            ]}
          />
        </div>

        {modality === 'images' && (
          <div className="bar-center">
            <div className="proj-picker">
              <FolderOpen size={14} />
              <select
                aria-label="Активный проект"
                value={project?.id || ''}
                onChange={(e) => setProject(projects.find((p) => p.id === e.target.value) || null)}
              >
                {!projects.length && <option value="">Нет проектов</option>}
                {projects.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </select>
              <ChevronDown size={13} />
            </div>

            <Button
              variant="icon"
              size="md"
              title="Новый проект"
              aria-label="Создать новый проект"
              onClick={() => {
                setNewName('')
                setNewPath('')
                setNewModal(true)
              }}
            >
              <Plus size={15} />
            </Button>

            {isRunning ? (
              <div className="run-pill">
                <LoaderCircle className="spin" size={14} />
                <span>
                  {scanning ? 'Сканирование папки…' : job?.stage || 'Анализ…'}{' '}
                  {!scanning && job?.progress != null ? `${job.progress}%` : ''}
                </span>
                {!scanning && (
                  <span className="run-mini-bar">
                    <i style={{ width: `${job?.progress || 10}%` }} />
                  </span>
                )}
                {!scanning && (
                  <Button variant="danger" size="sm" onClick={cancelRun}>
                    <Square size={11} /> Стоп
                  </Button>
                )}
              </div>
            ) : (
              project && (
                <Button
                  variant="primary"
                  size="md"
                  onClick={() =>
                    datasetPath.trim()
                      ? runOneClickCheck()
                      : hasDesktopBridge
                        ? pickFolderAndCheck(true)
                        : setParamsModal(true)
                  }
                  title="Автоматически просканировать папку и запустить ML-проверку"
                >
                  <Play size={13} />
                  {datasetPath.trim() ? 'Проверить датасет' : 'Выбрать папку'}
                </Button>
              )
            )}
          </div>
        )}

        <div className="bar-right">
          {modality === 'images' && project && (
            <>
              <Button
                variant="secondary"
                size="md"
                onClick={() => setParamsModal(true)}
                title="Параметры анализа и папка датасета"
              >
                <SlidersHorizontal size={14} /> Параметры
              </Button>

              <div className="pop-anchor" onClick={(e) => e.stopPropagation()}>
                <Button
                  variant="secondary"
                  size="md"
                  onClick={() => setExportOpen((o) => !o)}
                  disabled={!hasDataset}
                >
                  <ArrowDownToLine size={14} /> Экспорт
                </Button>
                {exportOpen && (
                  <div className="pop-menu">
                    <button type="button" className="pop-item" onClick={() => download('export.zip')}>
                      <Archive size={15} />
                      <div>
                        <b>Очищенная копия (ZIP)</b>
                        <small>
                          Исключено подтверждённых: {fmt(summary?.reviews?.confirmed || 0)} из{' '}
                          {fmt(summary?.images?.total || 0)}
                        </small>
                      </div>
                    </button>
                    <button type="button" className="pop-item" onClick={() => download('report.pdf')}>
                      <FileBarChart size={15} />
                      <div>
                        <b>Сводный отчёт (PDF)</b>
                        <small>Статистика проверок и решений для документации</small>
                      </div>
                    </button>
                    <button type="button" className="pop-item" onClick={() => download('report.csv')}>
                      <FileText size={15} />
                      <div>
                        <b>Таблица находок (CSV)</b>
                        <small>Все файлы, вероятности OOF и статусы</small>
                      </div>
                    </button>
                  </div>
                )}
              </div>
            </>
          )}
        </div>
      </header>

      {/* ==================== MAIN BODY ==================== */}
      {modality === 'text' ? (
        <main className="stub-screen">
          <div className="stub-card">
            <Badge tone="warn" pill>
              В разработке · Roadmap P2
            </Badge>
            <div className="stub-icon">
              <FileText size={24} />
            </div>
            <h2>Аудит текстовых датасетов (NLP)</h2>
            <p>
              Запланированное расширение SetLens для проверки размеченных текстовых выборок на
              подмену классов, смысловые выбросы и дубликаты перед обучением языковых моделей.
            </p>
            <div className="stub-features">
              <div>
                <Sparkles size={14} /> Форматы CSV / JSONL / Parquet (колонки text, label)
              </div>
              <div>
                <Layers3 size={14} /> Локальные текстовые ONNX-эмбеддинги (MiniLM / E5) + 5-fold OOF Cleanlab
              </div>
              <div>
                <ShieldCheck size={14} /> Поиск точных и нечётких дубликатов, 100% локально на CPU
              </div>
            </div>
            <Button variant="primary" size="lg" onClick={() => setModality('images')}>
              <ArrowLeft size={14} /> Вернуться к аудиту изображений
            </Button>
          </div>
        </main>
      ) : modality === 'audio' ? (
        <main className="stub-screen">
          <div className="stub-card">
            <Badge tone="warn" pill>
              В разработке · Roadmap P2
            </Badge>
            <div className="stub-icon">
              <Mic size={24} />
            </div>
            <h2>Аудит аудио-датасетов (Audio)</h2>
            <p>
              Перспективный модуль SetLens для проверки звуковых выборок и речевых корпусов на
              повреждённые дорожки, тишину, клиппинг и ошибки разметки классов.
            </p>
            <div className="stub-features">
              <div>
                <Sparkles size={14} /> Форматы WAV / FLAC / MP3 + метаданные (labels.csv)
              </div>
              <div>
                <Layers3 size={14} /> Спектральные и нейросетевые аудио-эмбеддинги + Cleanlab OOF
              </div>
              <div>
                <ShieldCheck size={14} /> Автоматическое выявление пустых записей, обрывов и дубликатов
              </div>
            </div>
            <Button variant="primary" size="lg" onClick={() => setModality('images')}>
              <ArrowLeft size={14} /> Вернуться к аудиту изображений
            </Button>
          </div>
        </main>
      ) : (
        <div className="workspace">
          {/* ==================== LEFT LIBRARY RAIL ==================== */}
          <aside className="rail-left">
            <div className="rail-scroll">
              <div className="rail-section">
                <div className="rail-title">Выборки</div>
                <div className="rail-group">
                  <button
                    type="button"
                    className={`rail-item ${smartView === 'all' ? 'active' : ''}`}
                    onClick={() => setSmartView('all')}
                  >
                    <ImageIcon size={14} />
                    <span>Все изображения</span>
                    <Badge pill mono>
                      {fmt(items.length)}
                    </Badge>
                  </button>
                  <button
                    type="button"
                    className={`rail-item ${smartView === 'flagged' ? 'active' : ''}`}
                    onClick={() => setSmartView('flagged')}
                  >
                    <AlertTriangle size={14} />
                    <span>Подозрительные</span>
                    <Badge pill mono tone={counts.flagged ? 'warn' : 'neutral'}>
                      {fmt(counts.flagged)}
                    </Badge>
                  </button>
                  <button
                    type="button"
                    className={`rail-item ${smartView === 'integrity' ? 'active' : ''}`}
                    onClick={() => setSmartView('integrity')}
                  >
                    <Layers3 size={14} />
                    <span>Битые и дубли</span>
                    <Badge pill mono tone={counts.integrity ? 'warn' : 'neutral'}>
                      {fmt(counts.integrity)}
                    </Badge>
                  </button>
                  <button
                    type="button"
                    className={`rail-item ${smartView === 'control' ? 'active' : ''}`}
                    onClick={() => setSmartView('control')}
                  >
                    <CheckCheck size={14} />
                    <span>Контроль чистых</span>
                    <Badge pill mono>
                      {fmt(controlMeta.total_unflagged)}
                    </Badge>
                  </button>
                </div>
              </div>

              <div className="rail-section">
                <div className="rail-title">Решения</div>
                <div className="rail-group">
                  <button
                    type="button"
                    className={`rail-item ${smartView === 'pending' ? 'active' : ''}`}
                    onClick={() => setSmartView('pending')}
                  >
                    <Clock3 size={14} />
                    <span>Ждут решения</span>
                    <Badge pill mono tone={counts.pending ? 'danger' : 'neutral'}>
                      {fmt(counts.pending)}
                    </Badge>
                  </button>
                  <button
                    type="button"
                    className={`rail-item ${smartView === 'confirmed' ? 'active' : ''}`}
                    onClick={() => setSmartView('confirmed')}
                  >
                    <Check size={14} />
                    <span>Подтверждённые</span>
                    <Badge pill mono tone={counts.confirmed ? 'ok' : 'neutral'}>
                      {fmt(counts.confirmed)}
                    </Badge>
                  </button>
                  <button
                    type="button"
                    className={`rail-item ${smartView === 'rejected' ? 'active' : ''}`}
                    onClick={() => setSmartView('rejected')}
                  >
                    <X size={14} />
                    <span>Отклонённые</span>
                    <Badge pill mono>
                      {fmt(counts.rejected)}
                    </Badge>
                  </button>
                </div>
              </div>

              {classesList.length > 0 && (
                <div className="rail-section">
                  <div className="rail-title">
                    <span>Классы ({classesList.length})</span>
                    {classFilter !== 'all' && (
                      <button
                        type="button"
                        className="rail-clear"
                        onClick={() => setClassFilter('all')}
                      >
                        Сбросить
                      </button>
                    )}
                  </div>
                  <div className="rail-group">
                    {classesList.map((c) => (
                      <button
                        type="button"
                        key={c.name}
                        className={`rail-item cls-item ${classFilter === c.name ? 'active' : ''}`}
                        onClick={() => setClassFilter(classFilter === c.name ? 'all' : c.name)}
                      >
                        <div className="cls-item-top">
                          <span>{c.name}</span>
                          <Badge pill mono>
                            {fmt(c.count)}
                          </Badge>
                        </div>
                        <div className="cls-bar">
                          <i style={{ width: `${Math.max(5, c.pct)}%` }} />
                        </div>
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {Object.keys(counts.dets).length > 0 && (
                <div className="rail-section">
                  <div className="rail-title">
                    <span>Детекторы</span>
                    {detectorFilter !== 'all' && (
                      <button
                        type="button"
                        className="rail-clear"
                        onClick={() => setDetectorFilter('all')}
                      >
                        Сбросить
                      </button>
                    )}
                  </div>
                  <div className="rail-group">
                    {Object.entries(counts.dets).map(([d, cnt]) => (
                      <button
                        type="button"
                        key={d}
                        className={`rail-item ${detectorFilter === d ? 'active' : ''}`}
                        onClick={() => setDetectorFilter(detectorFilter === d ? 'all' : d)}
                      >
                        <Sparkles size={13} />
                        <span>{detName(d)}</span>
                        <Badge pill mono>
                          {fmt(cnt)}
                        </Badge>
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>

            <div className="rail-footer">
              <div className="engine-status">
                <i className={`dot ${health ? '' : 'off'}`} />
                <span>
                  {health
                    ? health.onnx_ready
                      ? 'ResNet18 224×224 ONNX'
                      : 'Локальный движок готов'
                    : 'Служба не подключена'}
                </span>
              </div>
              <small>Локально · Read-Only · v{health?.version || '0.3.1'}</small>
            </div>
          </aside>

          {/* ==================== CENTER STAGE ==================== */}
          <section className="stage">
            {loadingProjects ? (
              <div className="stage-scroll">
                <div className="photo-grid" aria-busy="true" aria-label="Загрузка проектов">
                  {Array.from({ length: 8 }).map((_, idx) => (
                    <div className="tile-skeleton" key={idx}>
                      <div className="tile-skeleton__thumb" />
                      <div className="tile-skeleton__body">
                        <Skeleton height={13} width="72%" />
                        <Skeleton height={11} width="48%" />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            ) : !project ? (
              <div className="onboard-stage">
                <EmptyState
                  icon={<FolderOpen size={22} />}
                  title="Создайте первый проект аудита"
                  description="SetLens проверит датасет изображений на подменённые метки (Cleanlab), визуальные выбросы и дубликаты локально без изменения исходных файлов."
                  action={
                    <Button variant="primary" size="lg" onClick={() => setNewModal(true)}>
                      <Plus size={15} /> Создать проект
                    </Button>
                  }
                />
              </div>
            ) : !hasDataset && !loadingProject ? (
              <div className="onboard-stage">
                <EmptyState
                  icon={<FolderOpen size={22} />}
                  title="Подключите папку с датасетом"
                  description={
                    <>
                      Укажите папку с подпапками классов или файлом <code>labels.csv</code> —
                      SetLens просканирует снимки и сразу запустит поиск подменённых меток и
                      аномалий.
                    </>
                  }
                  action={
                    <div style={{ width: '100%' }}>
                      <div className="onboard-path">
                        <Input
                          mono
                          value={datasetPath}
                          onChange={(e) => setDatasetPath(e.target.value)}
                          placeholder="D:\datasets\my-images"
                          onKeyDown={(e) => e.key === 'Enter' && runOneClickCheck()}
                        />
                        {hasDesktopBridge && (
                          <Button
                            variant="secondary"
                            size="lg"
                            onClick={() => pickFolderAndCheck(false)}
                          >
                            Обзор…
                          </Button>
                        )}
                      </div>
                      <div className="ui-empty__action">
                        <Button
                          variant="primary"
                          size="lg"
                          loading={scanning}
                          disabled={isRunning || !datasetPath.trim()}
                          onClick={() => runOneClickCheck()}
                        >
                          <Play size={14} /> Загрузить и проверить
                        </Button>
                      </div>
                      <div className="onboard-hint">
                        Режим «только чтение» · Поддерживаются JPG, PNG, BMP, WEBP, TIFF
                      </div>
                    </div>
                  }
                />
              </div>
            ) : (
              <>
                <div className="stage-bar">
                  <div className="search-wrap">
                    <Search size={14} />
                    <input
                      value={query}
                      onChange={(e) => setQuery(e.target.value)}
                      placeholder="Поиск файла, класса или прогноза…"
                    />
                    {query && (
                      <button
                        type="button"
                        className="search-clear"
                        onClick={() => setQuery('')}
                        title="Очистить поиск"
                        aria-label="Очистить поиск"
                      >
                        <X size={13} />
                      </button>
                    )}
                  </div>

                  <Tabs
                    ariaLabel="Фильтр по риску"
                    size="sm"
                    value={riskFilter}
                    onChange={setRiskFilter}
                    options={[
                      { value: 'all', label: 'Все' },
                      { value: 'high', label: '≥75%' },
                      { value: 'mid', label: '45–74%' },
                    ]}
                  />

                  <select
                    className="stage-select"
                    aria-label="Сортировка"
                    value={sortBy}
                    onChange={(e) => setSortBy(e.target.value as SortKey)}
                  >
                    <option value="risk">Приоритет ↓</option>
                    <option value="name">Имя А–Я</option>
                    <option value="class">Класс А–Я</option>
                    <option value="status">Статус</option>
                  </select>

                  <Tabs
                    ariaLabel="Вид отображения"
                    size="sm"
                    value={viewMode}
                    onChange={setViewMode}
                    options={[
                      { value: 'grid', label: <Grid2x2 size={14} />, title: 'Визуальная галерея' },
                      { value: 'table', label: <List size={14} />, title: 'Компактная таблица' },
                    ]}
                  />

                  {smartView === 'control' && (
                    <Button
                      variant="secondary"
                      size="sm"
                      onClick={() => project && loadControlSample(project.id, controlMeta.seed + 1)}
                    >
                      <RefreshCw size={12} /> Новая выборка
                    </Button>
                  )}

                  {filteredItems.length > 0 && (
                    <Button
                      variant="secondary"
                      size="sm"
                      onClick={() => setFocusMode(true)}
                      title="Открыть полноэкранный режим последовательного разбора"
                    >
                      <Maximize2 size={12} /> Разбор
                    </Button>
                  )}

                  <span className="stage-count">{fmt(filteredItems.length)}</span>
                </div>

                {activeFilters.length > 0 && (
                  <div className="chips-bar">
                    {activeFilters.map((f) => (
                      <button type="button" key={f.key} className="chip" onClick={f.clear}>
                        <span>{f.label}</span>
                        <X size={11} />
                      </button>
                    ))}
                    <button type="button" className="chips-clear" onClick={clearFilters}>
                      Сбросить всё
                    </button>
                  </div>
                )}

                <div className="stage-scroll">
                  {loadingProject && !items.length ? (
                    <div className="photo-grid" aria-busy="true" aria-label="Загрузка изображений">
                      {Array.from({ length: 12 }).map((_, idx) => (
                        <div className="tile-skeleton" key={idx}>
                          <div className="tile-skeleton__thumb" />
                          <div className="tile-skeleton__body">
                            <Skeleton height={13} width="72%" />
                            <Skeleton height={11} width="48%" />
                          </div>
                        </div>
                      ))}
                    </div>
                  ) : !visibleItems.length ? (
                    <div className="empty-stage-wrap">
                      <EmptyState
                        subtle
                        title="Нет изображений по выбранным условиям"
                        description="Переключите выборку в левом меню или сбросьте активные фильтры поиска."
                        action={
                          activeFilters.length > 0 ? (
                            <Button variant="secondary" size="md" onClick={clearFilters}>
                              Сбросить фильтры
                            </Button>
                          ) : smartView !== 'all' ? (
                            <Button
                              variant="secondary"
                              size="md"
                              onClick={() => setSmartView('all')}
                            >
                              Показать все изображения
                            </Button>
                          ) : undefined
                        }
                      />
                    </div>
                  ) : viewMode === 'grid' ? (
                    <div className="photo-grid">
                      {visibleItems.map((i) => {
                        const isSel = activeItem?.id === i.id
                        const tier = riskTier(i.risk)
                        const pct = i.risk != null ? Math.round(i.risk * 100) : null
                        return (
                          <button
                            type="button"
                            key={i.id}
                            className={`photo-tile ${isSel ? 'selected' : ''}`}
                            onClick={() => {
                              setSelectedId(i.id)
                              setInspTab('item')
                            }}
                            onDoubleClick={() =>
                              i.validation_status !== 'corrupt' && setLightboxItem(i)
                            }
                          >
                            <div className="tile-thumb">
                              {i.validation_status === 'corrupt' ? (
                                <div className="tile-corrupt">
                                  <AlertTriangle size={22} />
                                  <span>Битый файл</span>
                                </div>
                              ) : (
                                <img
                                  src={`${API}/images/${i.id}/preview?w=360`}
                                  loading="lazy"
                                  alt={i.file_name}
                                />
                              )}
                              <div className="tile-badges">
                                {pct != null ? (
                                  <span className={`risk-tag ${tier}`}>{pct}%</span>
                                ) : (
                                  <span />
                                )}
                                {i.review_status && i.review_status !== 'pending' && (
                                  <span className={`rev-dot ${i.review_status}`}>
                                    {i.review_status === 'confirmed' ? (
                                      <Check size={12} />
                                    ) : i.review_status === 'rejected' ? (
                                      <X size={12} />
                                    ) : (
                                      <Clock3 size={11} />
                                    )}
                                  </span>
                                )}
                              </div>
                            </div>
                            <div className="tile-meta">
                              <div className="tile-name" title={i.file_name}>
                                {i.file_name}
                              </div>
                              <div className="tile-class-line">
                                <span>{i.class_name}</span>
                                {i.predicted_label && i.predicted_label !== i.class_name && (
                                  <span className="tile-pred">→ {i.predicted_label}</span>
                                )}
                              </div>
                            </div>
                          </button>
                        )
                      })}
                    </div>
                  ) : (
                    <div className="table-wrap">
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th>Файл</th>
                            <th>Метка и прогноз</th>
                            <th>Причина</th>
                            <th>Риск</th>
                            <th>Статус</th>
                          </tr>
                        </thead>
                        <tbody>
                          {visibleItems.map((i) => {
                            const isSel = activeItem?.id === i.id
                            const tier = riskTier(i.risk)
                            const pct = i.risk != null ? Math.round(i.risk * 100) : null
                            return (
                              <tr
                                key={i.id}
                                className={isSel ? 'selected' : ''}
                                onClick={() => {
                                  setSelectedId(i.id)
                                  setInspTab('item')
                                }}
                                onDoubleClick={() =>
                                  i.validation_status !== 'corrupt' && setLightboxItem(i)
                                }
                              >
                                <td>
                                  <div className="tbl-file">
                                    {i.validation_status === 'corrupt' ? (
                                      <div className="tbl-corrupt">
                                        <AlertTriangle size={14} />
                                      </div>
                                    ) : (
                                      <img
                                        src={`${API}/images/${i.id}/preview?w=160`}
                                        loading="lazy"
                                        alt=""
                                      />
                                    )}
                                    <div>
                                      <b>{i.file_name}</b>
                                      <small>{i.file_path}</small>
                                    </div>
                                  </div>
                                </td>
                                <td>
                                  <div className="tile-class-line">
                                    <span className="tbl-class-name">{i.class_name}</span>
                                    {i.predicted_label && i.predicted_label !== i.class_name && (
                                      <span className="tile-pred">→ {i.predicted_label}</span>
                                    )}
                                  </div>
                                </td>
                                <td>
                                  {i.reasons_list?.[0] ||
                                    i.reasons ||
                                    (i.validation_status === 'corrupt'
                                      ? 'Не удалось декодировать'
                                      : '—')}
                                </td>
                                <td>
                                  {pct != null ? (
                                    <span className={`risk-tag ${tier}`}>{pct}%</span>
                                  ) : (
                                    '—'
                                  )}
                                </td>
                                <td>
                                  <Badge tone={statusTone(i.review_status || i.validation_status)}>
                                    {STATUS_LABELS[i.review_status || i.validation_status] || '—'}
                                  </Badge>
                                </td>
                              </tr>
                            )
                          })}
                        </tbody>
                      </table>
                    </div>
                  )}

                  {totalPages > 1 && (
                    <div className="pager-bar">
                      <Button
                        variant="secondary"
                        size="sm"
                        disabled={safePage === 0}
                        onClick={() => setPageIdx(safePage - 1)}
                      >
                        <ArrowLeft size={13} /> Назад
                      </Button>
                      <span>
                        {safePage + 1} / {totalPages}
                      </span>
                      <Button
                        variant="secondary"
                        size="sm"
                        disabled={safePage >= totalPages - 1}
                        onClick={() => setPageIdx(safePage + 1)}
                      >
                        Вперёд <ArrowRight size={13} />
                      </Button>
                    </div>
                  )}
                </div>
              </>
            )}
          </section>

          {/* ==================== RIGHT INSPECTOR PANE ==================== */}
          <aside className="inspector">
            <div className="insp-tabs">
              <Tabs
                ariaLabel="Вкладки инспектора"
                size="sm"
                value={activeItem ? inspTab : 'summary'}
                onChange={setInspTab}
                options={[
                  {
                    value: 'item',
                    label: 'Инспектор',
                    disabled: !activeItem,
                    title: !activeItem ? 'Выберите снимок для просмотра деталей' : undefined,
                  },
                  { value: 'summary', label: 'Сводка' },
                ]}
              />
              {project && (
                <Button
                  variant="icon"
                  size="sm"
                  loading={loadingProject}
                  title="Обновить данные"
                  aria-label="Обновить данные проекта"
                  onClick={() => loadProject(project)}
                >
                  {!loadingProject && <RefreshCw size={12} />}
                </Button>
              )}
            </div>

            <div className="insp-scroll">
              {inspTab === 'item' && activeItem ? (
                renderInspectorDetails(activeItem, false)
              ) : (
                <>
                  <div className="stat-grid">
                    <div className="stat-card">
                      <span>Всего файлов</span>
                      <strong>{fmt(summary?.images?.total)}</strong>
                    </div>
                    <div className={`stat-card ${counts.flagged ? 'warn' : ''}`}>
                      <span>Сигналов</span>
                      <strong>{fmt(summary?.findings)}</strong>
                    </div>
                    <div className={`stat-card ${counts.confirmed ? 'ok' : ''}`}>
                      <span>Подтверждено</span>
                      <strong>{fmt(summary?.reviews?.confirmed)}</strong>
                    </div>
                    <div className={`stat-card ${summary?.images?.corrupt ? 'danger' : ''}`}>
                      <span>Битые / Дубли</span>
                      <strong>
                        {fmt(summary?.images?.corrupt)} / {fmt(summary?.images?.duplicates)}
                      </strong>
                    </div>
                  </div>

                  {summary?.imbalance_warning && (
                    <div className="signal-card">
                      <div className="signal-card-head">
                        <span>Дисбаланс классов</span>
                      </div>
                      <div>{summary.imbalance_warning}</div>
                    </div>
                  )}

                  <Card density="compact">
                    <div className="summary-block-title">
                      <span>Профиль сигналов</span>
                      <span className="summary-count-mono">
                        {fmt(counts.high + counts.mid + counts.low)}
                      </span>
                    </div>
                    <div className="stacked-bar">
                      {counts.high > 0 && (
                        <i
                          className="high"
                          style={{
                            width: `${(counts.high / Math.max(1, counts.high + counts.mid + counts.low)) * 100}%`,
                          }}
                        />
                      )}
                      {counts.mid > 0 && (
                        <i
                          className="mid"
                          style={{
                            width: `${(counts.mid / Math.max(1, counts.high + counts.mid + counts.low)) * 100}%`,
                          }}
                        />
                      )}
                      {counts.low > 0 && (
                        <i
                          className="low"
                          style={{
                            width: `${(counts.low / Math.max(1, counts.high + counts.mid + counts.low)) * 100}%`,
                          }}
                        />
                      )}
                    </div>
                    <div className="mini-legend">
                      <span className="legend-high">≥75%: {fmt(counts.high)}</span>
                      <span className="legend-mid">45–74%: {fmt(counts.mid)}</span>
                      <span className="legend-low">&lt;45%: {fmt(counts.low)}</span>
                    </div>
                  </Card>

                  <Card density="compact">
                    <div className="summary-block-title">
                      <span>Папка датасета (Read-Only)</span>
                      <button
                        type="button"
                        className="rail-clear"
                        onClick={() => setParamsModal(true)}
                      >
                        Изменить
                      </button>
                    </div>
                    <div className="path-chip">{project?.dataset_path || 'Не выбрана'}</div>
                  </Card>

                  {runs.length > 0 && (
                    <Card density="compact">
                      <div className="summary-block-title">
                        <span>Последние запуски</span>
                        <span className="summary-count-mono">{runs.length}</span>
                      </div>
                      {runs.slice(0, 5).map((r) => (
                        <div className="run-history-item" key={r.id}>
                          <span>{new Date(r.started_at).toLocaleString('ru-RU')}</span>
                          <span className="run-history-meta">
                            {fmt(r.findings_count)} сигн. · {r.duration ? `${r.duration.toFixed(1)}с` : '—'}
                          </span>
                        </div>
                      ))}
                    </Card>
                  )}

                  {summary?.scan_issues?.length > 0 && (
                    <Card density="compact">
                      <div className="summary-block-title">
                        <span>Проблемы сканирования</span>
                        <Badge tone="danger" mono>
                          {summary.scan_issues.length}
                        </Badge>
                      </div>
                      {summary.scan_issues.slice(0, 6).map((iss: any, idx: number) => (
                        <div className="path-chip" key={idx}>
                          {iss.item_path} — {iss.detail}
                        </div>
                      ))}
                    </Card>
                  )}
                </>
              )}
            </div>
          </aside>
        </div>
      )}

      {/* ==================== FOCUS CULLING OVERLAY (Explicit only!) ==================== */}
      {focusMode && activeItem && (
        <div className="backdrop" onMouseDown={(e) => e.target === e.currentTarget && setFocusMode(false)}>
          <div className="lightbox-box" role="dialog" aria-modal="true" aria-label="Режим разбора очереди">
            <div className="lightbox-head">
              <div>
                <b>Режим разбора очереди · {activeItem.file_name}</b>
                <small>
                  Клавиши: 1 — Проблема · 2 — В порядке · 3 — Отложить · ←/→ — Навигация · Esc —
                  Выход
                </small>
              </div>
              <button
                type="button"
                className="lightbox-close"
                onClick={() => setFocusMode(false)}
                aria-label="Закрыть режим разбора"
              >
                <X size={16} />
              </button>
            </div>
            <div className="focus-split">
              <div className="lightbox-canvas">
                {activeItem.validation_status === 'corrupt' ? (
                  <div className="tile-corrupt">
                    <AlertTriangle size={36} />
                    <span>Файл повреждён или не декодируется</span>
                  </div>
                ) : (
                  <img
                    key={activeItem.id}
                    src={`${API}/images/${activeItem.id}/preview`}
                    alt={activeItem.file_name}
                  />
                )}
              </div>
              <div className="focus-side">{renderInspectorDetails(activeItem, true)}</div>
            </div>
          </div>
        </div>
      )}

      {/* ==================== FULLSCREEN ZOOM LIGHTBOX ==================== */}
      {lightboxItem && (
        <div
          className="backdrop"
          onMouseDown={(e) => e.target === e.currentTarget && setLightboxItem(null)}
        >
          <div className="lightbox-box" role="dialog" aria-modal="true" aria-label="Просмотр изображения">
            <div className="lightbox-head">
              <div>
                <b>{lightboxItem.file_name}</b>
                <small>
                  {lightboxItem.file_path} · {lightboxItem.width || '?'}×
                  {lightboxItem.height || '?'} · {fmtSize(lightboxItem.size)}
                </small>
              </div>
              <button
                type="button"
                className="lightbox-close"
                onClick={() => setLightboxItem(null)}
                aria-label="Закрыть просмотр"
              >
                <X size={16} />
              </button>
            </div>
            <div className="lightbox-canvas">
              <img
                src={`${API}/images/${lightboxItem.id}/preview`}
                alt={lightboxItem.file_name}
              />
            </div>
          </div>
        </div>
      )}

      {/* ==================== NEW PROJECT MODAL ==================== */}
      {newModal && (
        <div className="backdrop" onMouseDown={(e) => e.target === e.currentTarget && setNewModal(false)}>
          <div className="modal-box" role="dialog" aria-modal="true">
            <div className="modal-head">
              <h2>Новый проект</h2>
              <Button variant="icon" size="md" onClick={() => setNewModal(false)} aria-label="Закрыть">
                <X size={16} />
              </Button>
            </div>
            <label className="field">
              Название проекта
              <input
                autoFocus
                value={newName}
                onChange={(e) => setNewName(e.target.value)}
                placeholder="Например, Аудит датасета цветов"
                onKeyDown={(e) => e.key === 'Enter' && createProject()}
              />
            </label>
            <label className="field">
              Папка датасета (необязательно)
              <div className="field-row">
                <input
                  value={newPath}
                  onChange={(e) => setNewPath(e.target.value)}
                  placeholder="D:\datasets\my-images"
                />
                {hasDesktopBridge && (
                  <Button
                    variant="secondary"
                    size="lg"
                    onClick={async () => {
                      const p = await window.pywebview?.api?.pick_folder?.()
                      if (p) {
                        setNewPath(p)
                        if (!newName.trim()) {
                          const baseName = p.replace(/[\\/]+$/, '').split(/[\\/]/).pop() || ''
                          if (baseName) setNewName(baseName)
                        }
                      }
                    }}
                  >
                    Обзор…
                  </Button>
                )}
              </div>
            </label>
            <div className="modal-footer">
              <Button variant="secondary" size="md" onClick={() => setNewModal(false)}>
                Отмена
              </Button>
              <Button
                variant="primary"
                size="md"
                loading={creatingProject}
                disabled={!newName.trim()}
                onClick={createProject}
              >
                {newPath.trim() ? 'Создать и проверить' : 'Создать проект'}
              </Button>
            </div>
          </div>
        </div>
      )}

      {/* ==================== PARAMETERS & SETTINGS MODAL ==================== */}
      {paramsModal && project && (
        <div
          className="backdrop"
          onMouseDown={(e) => e.target === e.currentTarget && setParamsModal(false)}
        >
          <div className="modal-box" role="dialog" aria-modal="true">
            <div className="modal-head">
              <h2>Параметры проверки и проекта</h2>
              <Button variant="icon" size="md" onClick={() => setParamsModal(false)} aria-label="Закрыть">
                <X size={16} />
              </Button>
            </div>

            <label className="field">
              Путь к папке датасета (Read-Only)
              <div className="field-row">
                <input
                  value={datasetPath}
                  onChange={(e) => setDatasetPath(e.target.value)}
                  placeholder="D:\datasets\my-images"
                />
                {hasDesktopBridge && (
                  <Button
                    variant="secondary"
                    size="lg"
                    onClick={() => pickFolderAndCheck(false)}
                  >
                    Обзор…
                  </Button>
                )}
              </div>
            </label>

            <div className="field">
              Активные методы обнаружения
              <div style={{ marginTop: 6 }}>
                {(modules.length
                  ? modules
                  : [
                      {
                        id: 'label_quality',
                        name: 'Подмена меток (Cleanlab)',
                        description: 'ResNet18 224×224 + L2Norm + 5-fold OOF LogisticRegression.',
                      },
                      {
                        id: 'visual_anomaly',
                        name: 'Визуальные аномалии (Isolation Forest)',
                        description: 'Поиск статистических выбросов внутри классов (z ≥ 2.2).',
                      },
                      {
                        id: 'duplicates',
                        name: 'Полные дубликаты (SHA-256)',
                        description: 'Точные и кросс-классовые дубликаты с OOF-выбором оригинала.',
                      },
                    ]
                ).map((m: any) => (
                  <label
                    className={`check-card ${detectors.includes(m.id) ? 'on' : ''}`}
                    key={m.id}
                  >
                    <input
                      type="checkbox"
                      checked={detectors.includes(m.id)}
                      onChange={() => toggleDetector(m.id)}
                    />
                    <div>
                      <b>{m.name}</b>
                      <small>{m.description}</small>
                    </div>
                  </label>
                ))}
              </div>
            </div>

            <div className="field">
              Фолды кросс-валидации (Cleanlab OOF)
              <div className="range-line">
                <input
                  type="range"
                  min="2"
                  max="5"
                  value={cvFolds}
                  onChange={(e) => setCvFolds(Number(e.target.value))}
                />
                <b>{cvFolds}</b>
              </div>
            </div>

            <div className="field">
              Чувствительность Isolation Forest
              <div className="range-line">
                <input
                  type="range"
                  min="1"
                  max="20"
                  value={contamination}
                  onChange={(e) => setContamination(Number(e.target.value))}
                />
                <b>{contamination}%</b>
              </div>
            </div>

            <div className="danger-zone">
              <div>
                <b>Удалить проект «{project.name}»</b>
                <small>Удалит только метаданные в SQLite. Папка датасета не затрагивается.</small>
              </div>
              <Button variant="danger" size="sm" onClick={removeProject}>
                <Trash2 size={13} /> Удалить
              </Button>
            </div>

            <div className="modal-footer">
              <Button variant="secondary" size="md" onClick={() => setParamsModal(false)}>
                Закрыть
              </Button>
              <Button
                variant="primary"
                size="md"
                disabled={isRunning || !detectors.length || !datasetPath.trim()}
                onClick={() => {
                  setParamsModal(false)
                  runOneClickCheck()
                }}
              >
                <Play size={13} /> Применить и проверить
              </Button>
            </div>
          </div>
        </div>
      )}

      {/* ==================== TOAST ==================== */}
      {(message || error) && (
        <div className={`toast ${error ? 'err' : ''}`}>
          <span>{error || message}</span>
          <button
            type="button"
            className="toast-close"
            aria-label="Закрыть уведомление"
            onClick={() => {
              setMessage('')
              setError('')
            }}
          >
            <X size={14} />
          </button>
        </div>
      )}
    </div>
  )
}
