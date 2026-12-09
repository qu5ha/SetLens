import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  Activity,
  AlertTriangle,
  ArrowDownToLine,
  ArrowLeft,
  ArrowRight,
  Check,
  CheckCheck,
  ChevronDown,
  CircleHelp,
  Clock3,
  Database,
  FileBarChart,
  FolderOpen,
  Gauge,
  Image,
  Layers3,
  ListChecks,
  LoaderCircle,
  Plus,
  RefreshCw,
  Search,
  Settings2,
  ShieldAlert,
  SlidersHorizontal,
  Square,
  Trash2,
  X,
  ZoomIn,
} from 'lucide-react'

const API_ROOT =
  import.meta.env.VITE_API_URL ||
  (window.location.port === '5173' ? 'http://127.0.0.1:8000' : '')
const API = `${API_ROOT.replace(/\/$/, '')}/api`

type Page =
  | 'overview'
  | 'dataset'
  | 'analysis'
  | 'results'
  | 'review'
  | 'reports'
  | 'modules'
  | 'settings'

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
        save_export?: (projectId: string, kind: string) => Promise<{ saved: boolean; path?: string; error?: string }>
      }
    }
  }
}

const DETECTOR_LABELS: Record<string, string> = {
  label_quality: 'Подмена меток (Cleanlab)',
  visual_anomaly: 'Визуальная аномалия',
  duplicates: 'Дубликат (SHA-256)',
  spectral: 'Спектральный анализ',
}

const nav: { id: Page; label: string; icon: any }[] = [
  { id: 'overview', label: 'Обзор', icon: Gauge },
  { id: 'dataset', label: 'Датасет', icon: Database },
  { id: 'analysis', label: 'Анализ', icon: SlidersHorizontal },
  { id: 'results', label: 'Результаты', icon: Image },
  { id: 'review', label: 'Проверка', icon: ListChecks },
  { id: 'reports', label: 'Отчёты', icon: FileBarChart },
  { id: 'modules', label: 'Модули', icon: Layers3 },
  { id: 'settings', label: 'Настройки', icon: Settings2 },
]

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
const detectorName = (id: string) => DETECTOR_LABELS[id] || id
const formatDetectors = (raw: string | null | undefined) =>
  raw
    ? raw
        .split(',')
        .filter(Boolean)
        .map(detectorName)
        .join(', ')
    : 'Проверка файла'

export default function App() {
  const [projects, setProjects] = useState<Project[]>([])
  const [project, setProject] = useState<Project | null>(null)
  const [page, setPage] = useState<Page>('overview')
  const [summary, setSummary] = useState<any>(null)
  const [items, setItems] = useState<Item[]>([])
  const [controlItems, setControlItems] = useState<Item[]>([])
  const [controlMeta, setControlMeta] = useState<{ total_unflagged: number; seed: number }>({
    total_unflagged: 0,
    seed: 42,
  })
  const [reviewMode, setReviewMode] = useState<'candidates' | 'control'>('candidates')
  const [runs, setRuns] = useState<any[]>([])
  const [modules, setModules] = useState<any[]>([])
  const [health, setHealth] = useState<any>(null)
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')
  const [modal, setModal] = useState(false)
  const [newName, setNewName] = useState('')
  const [datasetPath, setDatasetPath] = useState('')
  const [query, setQuery] = useState('')
  const [filter, setFilter] = useState('all')
  const [classFilter, setClassFilter] = useState('all')
  const [detectorFilter, setDetectorFilter] = useState('all')
  const [riskFilter, setRiskFilter] = useState('all')
  const [resultsPage, setResultsPage] = useState(0)
  const [detectors, setDetectors] = useState<string[]>([
    'label_quality',
    'visual_anomaly',
    'duplicates',
  ])
  const [contamination, setContamination] = useState(5)
  const [cvFolds, setCvFolds] = useState(5)
  const [currentReview, setCurrentReview] = useState(0)
  const [selectedReviewId, setSelectedReviewId] = useState<number | null>(null)
  const [zoomItem, setZoomItem] = useState<Item | null>(null)
  const [job, setJob] = useState<any>(null)
  const [hasDesktopBridge, setHasDesktopBridge] = useState(false)

  useEffect(() => {
    const checkBridge = () => {
      if (window.pywebview?.api?.pick_folder) {
        setHasDesktopBridge(true)
      }
    }
    checkBridge()
    window.addEventListener('pywebviewready', checkBridge)
    return () => window.removeEventListener('pywebviewready', checkBridge)
  }, [])

  const loadProjects = useCallback(async () => {
    const p = await api<Project[]>('/projects')
    setProjects(p)
    setProject((old) => (old ? p.find((x) => x.id === old.id) || p[0] || null : p[0] || null))
  }, [])

  const loadControlSample = useCallback(async (pid: string, seed = 42) => {
    try {
      const res = await api<{ total_unflagged: number; seed: number; items: Item[] }>(
        `/projects/${pid}/control-sample?size=12&seed=${seed}`
      )
      setControlItems(res.items || [])
      setControlMeta({ total_unflagged: res.total_unflagged || 0, seed: res.seed || seed })
    } catch {}
  }, [])

  const loadProject = useCallback(
    async (p: Project) => {
      setProject(p)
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
    },
    [loadControlSample]
  )

  useEffect(() => {
    api('/health')
      .then(setHealth)
      .catch((e) => setError(`Локальная служба недоступна: ${e.message}.`))
    loadProjects().catch((e) => setError(e.message))
  }, [loadProjects])

  useEffect(() => {
    if (project) loadProject(project).catch((e) => setError(e.message))
  }, [project?.id])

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
                  setMessage(
                    `Анализ завершён · обработано ${fmt(j.processed_count)}, сигналов ${fmt(j.findings_count)}`
                  )
                } else if (j.status === 'cancelled') {
                  setMessage('Анализ безопасно отменён.')
                } else {
                  setError(`Анализ завершился с ошибкой: ${j.error}`)
                }
              }
            })
            .catch(() => {}),
        700
      )
      return () => clearInterval(timer)
    }
  }, [job?.id, job?.status])

  useEffect(() => {
    if (message || error) {
      const id = setTimeout(() => {
        setMessage('')
        setError('')
      }, 5500)
      return () => clearTimeout(id)
    }
  }, [message, error])

  useEffect(() => {
    setResultsPage(0)
  }, [query, filter, classFilter, detectorFilter, riskFilter])

  useEffect(() => {
    if (!modal && !zoomItem) return
    const onEsc = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setZoomItem(null)
        setModal(false)
      }
    }
    window.addEventListener('keydown', onEsc)
    return () => window.removeEventListener('keydown', onEsc)
  }, [modal, zoomItem])

  const shown = useMemo(
    () =>
      items.filter((i) => {
        const hay = `${i.file_path} ${i.class_name} ${i.predicted_label || ''} ${formatDetectors(i.detectors)} ${i.reasons || ''}`.toLowerCase()
        if (!hay.includes(query.toLowerCase())) return false
        if (classFilter !== 'all' && i.class_name !== classFilter) return false
        if (detectorFilter !== 'all' && !i.detectors?.split(',').includes(detectorFilter)) return false
        if (riskFilter === 'high' && (i.risk == null || i.risk < 0.75)) return false
        if (riskFilter === 'medium' && (i.risk == null || i.risk < 0.45 || i.risk >= 0.75)) return false
        if (riskFilter === 'low' && (i.risk == null || i.risk >= 0.45)) return false
        if (filter === 'all') return i.risk != null || i.validation_status !== 'valid'
        if (filter === 'pending') return i.review_status === 'pending'
        if (filter === 'confirmed') return i.review_status === 'confirmed'
        if (filter === 'rejected') return i.review_status === 'rejected'
        if (filter === 'corrupt') return i.validation_status === 'corrupt'
        return true
      }),
    [items, query, filter, classFilter, detectorFilter, riskFilter]
  )

  const go = (p: Page) => {
    setPage(p)
    setSelectedReviewId(null)
    setCurrentReview(0)
  }

  const openInReview = (item: Item) => {
    setReviewMode('candidates')
    setSelectedReviewId(item.id)
    setPage('review')
  }

  async function pickFolder() {
    const picker = window.pywebview?.api?.pick_folder
    if (!picker) return
    try {
      const chosen = await picker()
      if (chosen) setDatasetPath(chosen)
    } catch (e: any) {
      setError(`Не удалось открыть диалог выбора папки: ${e.message}`)
    }
  }

  async function createProject() {
    if (!newName.trim()) return
    try {
      const p = await api<Project>('/projects', {
        method: 'POST',
        body: JSON.stringify({ name: newName.trim(), dataset_path: datasetPath.trim() || null }),
      })
      setProjects((x) => [p, ...x])
      setProject(p)
      setModal(false)
      setNewName('')
      setMessage('Проект создан')
    } catch (e: any) {
      setError(e.message)
    }
  }

  async function savePath() {
    if (!project) return
    try {
      const p = await api<Project>(`/projects/${project.id}`, {
        method: 'PATCH',
        body: JSON.stringify({ name: project.name, dataset_path: datasetPath.trim() || null }),
      })
      await loadProjects()
      setProject(p)
      setMessage('Путь сохранён')
    } catch (e: any) {
      setError(e.message)
    }
  }

  async function scan() {
    if (!project) return
    setBusy(true)
    setError('')
    try {
      if (datasetPath.trim() && datasetPath.trim() !== (project.dataset_path || '')) {
        await api<Project>(`/projects/${project.id}`, {
          method: 'PATCH',
          body: JSON.stringify({ name: project.name, dataset_path: datasetPath.trim() }),
        })
      }
      const r = await api<any>(`/projects/${project.id}/scan`, { method: 'POST' })
      await loadProjects()
      await loadProject({ ...project, dataset_path: datasetPath.trim() || project.dataset_path })
      setMessage(
        `Проверка завершена · ${fmt(r.total)} изображений, классов: ${fmt(r.classes)}, повреждённых: ${fmt(r.corrupt)}, дубликатов: ${fmt(r.duplicates)}`
      )
    } catch (e: any) {
      setError(e.message)
    } finally {
      setBusy(false)
    }
  }

  async function analyze() {
    if (!project) return
    setBusy(true)
    try {
      const j = await api<any>(`/projects/${project.id}/analyze`, {
        method: 'POST',
        body: JSON.stringify({
          detectors,
          contamination: contamination / 100,
          cv_folds: cvFolds,
        }),
      })
      setJob(j)
      setMessage('Анализ запущен в фоновом режиме')
    } catch (e: any) {
      setError(e.message)
    } finally {
      setBusy(false)
    }
  }

  async function cancelAnalysis() {
    if (!job?.id) return
    try {
      await api(`/runs/${job.id}/cancel`, { method: 'POST' })
      setJob((old: any) => (old ? { ...old, status: 'cancelling', stage: 'Остановка…' } : old))
    } catch (e: any) {
      setError(e.message)
    }
  }

  async function review(item: Item, status: string, reason?: string, comment?: string) {
    try {
      await api(`/images/${item.id}/review`, {
        method: 'POST',
        body: JSON.stringify({ status, reason: reason || null, comment: comment || null }),
      })
      setSelectedReviewId(null)
      await loadProject(project!)
      setMessage('Решение сохранено')
    } catch (e: any) {
      setError(e.message)
    }
  }

  async function removeProject() {
    if (!project) return
    if (
      !confirm(
        `Удалить проект «${project.name}» и сохранённые результаты? Исходный датасет не затрагивается.`
      )
    )
      return
    try {
      await api(`/projects/${project.id}`, { method: 'DELETE' })
      setProject(null)
      setSummary(null)
      await loadProjects()
      setMessage('Проект удалён')
    } catch (e: any) {
      setError(e.message)
    }
  }

  const download = async (kind: string) => {
    if (!project) return
    const desktopSave = window.pywebview?.api?.save_export
    if (desktopSave) {
      try {
        const res = await desktopSave(project.id, kind)
        if (res?.saved && res.path) {
          setMessage(`Файл сохранён: ${res.path}`)
        } else if (res?.error) {
          setError(res.error)
        }
      } catch (e: any) {
        setError(e.message)
      }
      return
    }
    window.open(`${API}/projects/${project.id}/${kind}`, '_blank')
  }

  const reviewQueue = useMemo(() => {
    if (reviewMode === 'control') return controlItems
    const pend = shown.filter((i) => i.review_status === 'pending')
    if (selectedReviewId != null) {
      const explicit = items.find((i) => i.id === selectedReviewId)
      if (explicit && !pend.some((p) => p.id === explicit.id)) {
        return [explicit, ...pend]
      }
    }
    return pend
  }, [reviewMode, controlItems, shown, items, selectedReviewId])

  const activeReview = useMemo(() => {
    if (selectedReviewId != null) {
      const exact = reviewQueue.find((i) => i.id === selectedReviewId)
      if (exact) return exact
    }
    return reviewQueue[currentReview] || reviewQueue[0]
  }, [reviewQueue, currentReview, selectedReviewId])

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">
            <img className="brand-image" src="/setlens-mark.svg" alt="" aria-hidden="true" />
          </div>
          <div>
            <strong>SetLens</strong>
            <small>DATASET INSPECTION</small>
          </div>
        </div>
        <div className="side-label">РАБОЧЕЕ ПРОСТРАНСТВО</div>
        <div className="project-switch">
          <FolderOpen size={16} />
          <select
            value={project?.id || ''}
            onChange={(e) => setProject(projects.find((p) => p.id === e.target.value) || null)}
          >
            <option value="" disabled>
              Выберите проект
            </option>
            {projects.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </select>
          <ChevronDown size={14} />
        </div>
        <button className="new-project" onClick={() => setModal(true)}>
          <Plus size={16} />
          Новый проект
        </button>
        <div className="side-label nav-label">АНАЛИЗ ДАННЫХ</div>
        <nav>
          {nav.map((n) => {
            const Icon = n.icon
            return (
              <button
                key={n.id}
                className={`nav-item ${page === n.id ? 'selected' : ''}`}
                onClick={() => go(n.id)}
              >
                <Icon size={17} />
                <span>{n.label}</span>
                {n.id === 'review' && project && (summary?.reviews?.pending || 0) > 0 && (
                  <b className="nav-count">{fmt(summary.reviews.pending)}</b>
                )}
              </button>
            )
          })}
        </nav>
        <div className="side-bottom">
          <div className={`connection ${health ? 'online' : 'offline'}`}>
            <i />
            {health
              ? health.onnx_ready
                ? 'ResNet18 ONNX готов'
                : 'Локальная служба готова'
              : 'Служба не подключена'}
          </div>
          <small>SetLens · версия {health?.version || '0.2.0'}</small>
        </div>
      </aside>

      <main className="main">
        <header className="topbar">
          <div className="crumb">
            <span>SetLens</span>
            <span className="slash">/</span>
            <strong>{nav.find((n) => n.id === page)?.label}</strong>
          </div>
          <div className="top-actions">
            {job && ['queued', 'running', 'cancelling'].includes(job.status) && (
              <button
                className="live-job-pill"
                onClick={() => go('analysis')}
                title="Открыть ход анализа"
              >
                <LoaderCircle className="spin" size={13} />
                <span>
                  Анализ · {job.progress || 0}%{job.stage ? ` · ${job.stage}` : ''}
                </span>
              </button>
            )}
            <span className="local-badge">
              <ShieldAlert size={14} />
              Данные остаются локально
            </span>
            <button
              className="icon-button"
              title="Обновить"
              onClick={() => project && loadProject(project)}
            >
              <RefreshCw size={16} />
            </button>
          </div>
        </header>

        {(message || error) && (
          <div className={`toast ${error ? 'toast-error' : ''}`}>
            <span>{error || message}</span>
            <button
              onClick={() => {
                setError('')
                setMessage('')
              }}
            >
              <X size={15} />
            </button>
          </div>
        )}

        {!project ? (
          <Empty onCreate={() => setModal(true)} />
        ) : (
          <div className="content">
            <div className="page-heading">
              <div>
                <div className="eyebrow">ПРОЕКТ / {project.name.toUpperCase()}</div>
                <h1>{nav.find((n) => n.id === page)?.label}</h1>
                <p>{pageDescription(page)}</p>
              </div>
              <div className="heading-actions">
                <button className="button secondary" onClick={() => loadProject(project)}>
                  <RefreshCw size={15} />
                  Обновить
                </button>
                {page === 'dataset' && (
                  <button className="button primary" onClick={scan} disabled={busy}>
                    <Activity size={15} />
                    {busy ? 'Проверка…' : 'Проверить датасет'}
                  </button>
                )}
              </div>
            </div>

            <div key={page} className="page-view">
              {page === 'overview' && (
                <Overview
                  summary={summary}
                  items={items}
                  runs={runs}
                  onGo={go}
                  onAnalyze={() => go('analysis')}
                />
              )}
              {page === 'dataset' && (
                <DatasetPage
                  project={project}
                  datasetPath={datasetPath}
                  setDatasetPath={setDatasetPath}
                  onPickFolder={hasDesktopBridge ? pickFolder : null}
                  onSave={savePath}
                  summary={summary}
                  items={items}
                  onScan={scan}
                  busy={busy}
                />
              )}
              {page === 'analysis' && (
                <AnalysisPage
                  detectors={detectors}
                  setDetectors={setDetectors}
                  contamination={contamination}
                  setContamination={setContamination}
                  cvFolds={cvFolds}
                  setCvFolds={setCvFolds}
                  modules={modules}
                  job={job}
                  onStart={analyze}
                  onCancel={cancelAnalysis}
                  busy={busy}
                  runs={runs}
                />
              )}
              {(page === 'results' || page === 'review') && (
                <ResultsPage
                  page={page}
                  items={shown}
                  allItems={items}
                  reviewQueue={reviewQueue}
                  activeReview={activeReview}
                  currentReview={currentReview}
                  setCurrentReview={(idx: number) => {
                    setSelectedReviewId(null)
                    setCurrentReview(idx)
                  }}
                  reviewMode={reviewMode}
                  setReviewMode={(m: 'candidates' | 'control') => {
                    setReviewMode(m)
                    setSelectedReviewId(null)
                    setCurrentReview(0)
                  }}
                  controlMeta={controlMeta}
                  onResampleControl={() =>
                    project && loadControlSample(project.id, controlMeta.seed + 1)
                  }
                  resultsPage={resultsPage}
                  setResultsPage={setResultsPage}
                  query={query}
                  setQuery={setQuery}
                  filter={filter}
                  setFilter={setFilter}
                  classFilter={classFilter}
                  setClassFilter={setClassFilter}
                  detectorFilter={detectorFilter}
                  setDetectorFilter={setDetectorFilter}
                  riskFilter={riskFilter}
                  setRiskFilter={setRiskFilter}
                  onOpenReview={openInReview}
                  onZoom={setZoomItem}
                  onReview={review}
                />
              )}
              {page === 'reports' && (
                <ReportsPage summary={summary} runs={runs} onDownload={download} />
              )}
              {page === 'modules' && <ModulesPage modules={modules} />}
              {page === 'settings' && (
                <SettingsPage
                  project={project}
                  setProject={setProject}
                  datasetPath={datasetPath}
                  setDatasetPath={setDatasetPath}
                  onPickFolder={hasDesktopBridge ? pickFolder : null}
                  onSave={savePath}
                  onDelete={removeProject}
                  health={health}
                />
              )}
            </div>
          </div>
        )}
      </main>

      {modal && (
        <div
          className="modal-backdrop"
          onMouseDown={(e) => {
            if (e.target === e.currentTarget) setModal(false)
          }}
        >
          <div className="modal">
            <div className="modal-head">
              <div>
                <span className="eyebrow">НОВАЯ РАБОЧАЯ ОБЛАСТЬ</span>
                <h2>Создать проект</h2>
              </div>
              <button className="icon-button" onClick={() => setModal(false)}>
                <X size={18} />
              </button>
            </div>
            <label>
              Название проекта
              <input
                autoFocus
                value={newName}
                onChange={(e) => setNewName(e.target.value)}
                placeholder="Например, CIFAR-10 аудит"
                onKeyDown={(e) => e.key === 'Enter' && createProject()}
              />
            </label>
            <label>
              Путь к датасету <span className="optional">необязательно</span>
              <div className="modal-path-row">
                <input
                  value={datasetPath}
                  onChange={(e) => setDatasetPath(e.target.value)}
                  placeholder="D:\datasets\my-images"
                />
                {hasDesktopBridge && (
                  <button
                    type="button"
                    className="button secondary compact"
                    onClick={pickFolder}
                  >
                    <FolderOpen size={14} />
                    Обзор…
                  </button>
                )}
              </div>
            </label>
            <div className="modal-note">
              <CircleHelp size={16} />
              Поддерживаются папки классов ImageFolder и файл labels.csv. Изображения не
              копируются и не изменяются.
            </div>
            <div className="modal-actions">
              <button className="button secondary" onClick={() => setModal(false)}>
                Отмена
              </button>
              <button
                className="button primary"
                onClick={createProject}
                disabled={!newName.trim()}
              >
                Создать проект
                <ArrowRight size={15} />
              </button>
            </div>
          </div>
        </div>
      )}

      {zoomItem && (
        <div
          className="modal-backdrop zoom-backdrop"
          onMouseDown={(e) => {
            if (e.target === e.currentTarget) setZoomItem(null)
          }}
        >
          <div className="zoom-modal">
            <div className="zoom-head">
              <div>
                <b>{zoomItem.file_name}</b>
                <small>
                  {zoomItem.file_path} · {zoomItem.width || '?'}×{zoomItem.height || '?'} ·{' '}
                  {fmtSize(zoomItem.size)}
                </small>
              </div>
              <button className="icon-button" onClick={() => setZoomItem(null)}>
                <X size={18} />
              </button>
            </div>
            <div className="zoom-canvas">
              <img src={`${API}/images/${zoomItem.id}/preview`} alt={zoomItem.file_name} />
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

function pageDescription(p: Page) {
  return (
    {
      overview: 'Состояние проекта и сводка последнего анализа.',
      dataset: 'Структура набора, целостность файлов и распределение по классам.',
      analysis: 'Выберите методы, параметры и запустите локальный анализ.',
      results: 'Ранжированный список кандидатов с сигналами подозрительности и причинами.',
      review: 'Выборочный аудит находок и контрольной выборки с сохранением решений.',
      reports: 'Сводная статистика, история запусков и безопасный экспорт.',
      modules: 'Состав анализаторов, используемые модели и их ограничения.',
      settings: 'Параметры проекта, локального хранения и обработки данных.',
    } as Record<Page, string>
  )[p]
}

function Empty({ onCreate }: { onCreate: () => void }) {
  return (
    <div className="empty-start">
      <div className="empty-icon">
        <Database size={25} />
      </div>
      <div className="eyebrow">НАЧАЛО РАБОТЫ</div>
      <h1>Создайте проект анализа</h1>
      <p>
        SetLens проверяет структуру датасета, выявляет потенциально подменённые метки (Confident
        Learning / Cleanlab) и визуальные аномалии на эмбеддингах ResNet18. Исходные файлы
        остаются нетронутыми.
      </p>
      <button className="button primary" onClick={onCreate}>
        <Plus size={16} />
        Создать проект
      </button>
    </div>
  )
}

function Overview({ summary: s, items, runs, onGo, onAnalyze }: any) {
  const total = s?.images?.total || 0
  const scanned = total > 0
  const pending = s?.reviews?.pending || 0
  const confirmed = s?.reviews?.confirmed || 0
  const rejected = s?.reviews?.rejected || 0
  const findings = s?.findings || 0
  const path = s?.project?.dataset_path
  const demo = String(path || '').toLowerCase().includes('demo_dataset')

  const reviewedCount = confirmed + rejected
  const auditPct = findings > 0 ? Math.min(100, Math.round((reviewedCount / findings) * 100)) : 0
  const ringRadius = 32
  const ringCirc = 2 * Math.PI * ringRadius
  const ringOffset = ringCirc * (1 - auditPct / 100)

  const riskStats = useMemo(() => {
    let high = 0
    let mid = 0
    let low = 0
    for (const i of (items || []) as Item[]) {
      if (i.risk == null) continue
      if (i.risk >= 0.75) high++
      else if (i.risk >= 0.45) mid++
      else low++
    }
    return { high, mid, low, total: high + mid + low }
  }, [items])

  const next = scanned
    ? pending > 0
      ? { title: 'Проверить кандидатов', icon: CheckCheck, action: () => onGo('review') }
      : { title: 'Запустить анализ', icon: Activity, action: onAnalyze }
    : { title: 'Выбрать папку датасета', icon: FolderOpen, action: () => onGo('dataset') }
  const NextIcon = next.icon

  const heroTitle = !scanned
    ? 'Начните с выбора набора данных'
    : pending > 0
      ? 'Анализ завершён — проверьте кандидатов'
      : s?.last_run
        ? 'Все сигналы последнего запуска разобраны'
        : 'Набор данных готов к анализу'

  const heroDesc = !scanned
    ? 'Укажите папку с изображениями. SetLens проверит файлы без изменения оригиналов, затем вы выберете методы анализа.'
    : pending > 0
      ? `Найдено ${fmt(findings)} подозрительных объектов, из них ${fmt(pending)} ждут вашего решения. Откройте очередь, чтобы подтвердить ошибки меток или отклонить ложные сигналы.`
      : s?.last_run
        ? 'Очередь проверки пуста. Можно экспортировать очищенный архив и PDF-отчёт или повторно запустить анализ с другими параметрами.'
        : 'Изучите сводку по классам и целостности, затем запустите анализ ResNet18 + Cleanlab.'

  return (
    <>
      <section className={scanned ? 'welcome-panel welcome-scanned' : 'welcome-panel'}>
        <div className="welcome-copy">
          <span className="eyebrow">SETLENS / АУДИТ ДАТАСЕТОВ</span>
          <h2>{heroTitle}</h2>
          <p>{heroDesc}</p>
          {path && (
            <div className="welcome-path">
              <FolderOpen size={16} />
              <span>{path}</span>
            </div>
          )}
          <button className="button primary welcome-action" onClick={next.action}>
            <NextIcon size={18} />
            {next.title}
            <ArrowRight size={17} />
          </button>
        </div>
        <aside className="welcome-focus">
          <span className="focus-kicker">
            {scanned ? (s?.last_run ? 'ПРОГРЕСС АУДИТА' : 'СЛЕДУЮЩИЙ ШАГ') : 'ПЕРВЫЙ ШАГ'}
          </span>
          {scanned && s?.last_run ? (
            <>
              <div className="gauge-row">
                <svg className="audit-ring" viewBox="0 0 80 80" aria-label={`Проверено ${auditPct}%`}>
                  <circle className="audit-ring-bg" cx="40" cy="40" r={ringRadius} />
                  <circle
                    className="audit-ring-fg"
                    cx="40"
                    cy="40"
                    r={ringRadius}
                    strokeDasharray={ringCirc}
                    strokeDashoffset={ringOffset}
                  />
                  <text className="audit-ring-text" x="40" y="40">
                    {auditPct}%
                  </text>
                </svg>
                <div className="gauge-meta">
                  <strong className="focus-value">{fmt(pending > 0 ? pending : findings)}</strong>
                  <b>{pending > 0 ? 'ждут проверки' : 'сигналов найдено'}</b>
                </div>
              </div>
              <p>
                {pending > 0
                  ? `Разобрано ${fmt(reviewedCount)} из ${fmt(findings)}. Проверьте верх очереди и подтвердите либо отклоните сигнал.`
                  : 'Новых непроверенных сигналов нет. Результаты доступны в журнале.'}
              </p>
              <button
                className="focus-link"
                onClick={() => onGo(pending > 0 ? 'review' : 'results')}
              >
                {pending > 0 ? 'Открыть очередь' : 'Открыть результаты'}
                <ArrowRight size={14} />
              </button>
            </>
          ) : scanned ? (
            <>
              <strong className="focus-step">02</strong>
              <b>Датасет просканирован</b>
              <p>
                Индекс построен ({fmt(total)} файлов). Переходите к выбору методов и запуску анализа.
              </p>
              <button className="focus-link" onClick={onAnalyze}>
                Перейти к анализу
                <ArrowRight size={14} />
              </button>
            </>
          ) : (
            <>
              <strong className="focus-step">01</strong>
              <b>Проверка папки</b>
              <p>SetLens определит структуру набора и проверит декодирование всех файлов.</p>
              <span className="focus-local">
                <ShieldAlert size={14} />
                Обработка выполняется локально
              </span>
            </>
          )}
        </aside>
      </section>

      <div className="workflow-strip">
        <button
          onClick={() => onGo('dataset')}
          className={scanned ? 'workflow-step step-done' : 'workflow-step step-current'}
        >
          <span>01</span>
          <div>
            <b>Набор данных</b>
            <small>{scanned ? 'Проверен' : 'Выбрать и проверить'}</small>
          </div>
          {scanned && <Check size={17} />}
        </button>
        <i />
        <button
          onClick={() => onGo('analysis')}
          className={
            s?.last_run
              ? 'workflow-step step-done'
              : scanned
                ? 'workflow-step step-current'
                : 'workflow-step step-wait'
          }
        >
          <span>02</span>
          <div>
            <b>Анализ</b>
            <small>{s?.last_run ? 'Запуск выполнен' : 'Выбрать методы'}</small>
          </div>
          {s?.last_run && <Check size={17} />}
        </button>
        <i />
        <button
          onClick={() => onGo('review')}
          className={
            pending
              ? 'workflow-step step-current'
              : s?.last_run
                ? 'workflow-step step-done'
                : 'workflow-step step-wait'
          }
        >
          <span>03</span>
          <div>
            <b>Выборочный аудит</b>
            <small>{pending ? `${pending} ждут проверки` : 'Проверить находки'}</small>
          </div>
          {s?.last_run && !pending && <Check size={17} />}
        </button>
      </div>

      {scanned && (
        <>
          <div className="overview-lower">
            <section className="dataset-snapshot">
              <div className="snapshot-heading">
                <div>
                  <span className="eyebrow">ТЕКУЩИЙ НАБОР</span>
                  <h3>Состояние данных</h3>
                </div>
                <button className="text-button" onClick={() => onGo('dataset')}>
                  Открыть набор <ArrowRight size={15} />
                </button>
              </div>
              <div className="snapshot-values">
                <div>
                  <strong>{fmt(total)}</strong>
                  <span>изображений</span>
                </div>
                <div>
                  <strong>{fmt(s?.images?.classes)}</strong>
                  <span>классов</span>
                </div>
                <div className={s?.images?.corrupt ? 'snapshot-warn' : ''}>
                  <strong>{fmt(s?.images?.corrupt)}</strong>
                  <span>нечитаемых</span>
                </div>
                <div className={s?.images?.duplicates ? 'snapshot-warn' : ''}>
                  <strong>{fmt(s?.images?.duplicates)}</strong>
                  <span>дубликатов</span>
                </div>
              </div>
              <p className="snapshot-caption">
                «Нечитаемые» — файлы, которые не удалось декодировать.
                {demo
                  ? ' В демонстрационном наборе намеренно добавлены подменённые метки, кросс-классовый дубликат и повреждённый файл.'
                  : ''}
              </p>
            </section>

            <section className="risk-dist-panel">
              <div className="snapshot-heading">
                <div>
                  <span className="eyebrow">ПРОФИЛЬ СИГНАЛОВ</span>
                  <h3>Распределение по приоритету</h3>
                </div>
                {riskStats.total > 0 && (
                  <button className="text-button" onClick={() => onGo('results')}>
                    Таблица <ArrowRight size={15} />
                  </button>
                )}
              </div>
              {riskStats.total > 0 ? (
                <>
                  <div
                    className="risk-stacked-bar"
                    title={`Высокий: ${riskStats.high}, Средний: ${riskStats.mid}, Низкий: ${riskStats.low}`}
                  >
                    {riskStats.high > 0 && (
                      <span
                        className="seg-high"
                        style={{ width: `${(riskStats.high / riskStats.total) * 100}%` }}
                      />
                    )}
                    {riskStats.mid > 0 && (
                      <span
                        className="seg-mid"
                        style={{ width: `${(riskStats.mid / riskStats.total) * 100}%` }}
                      />
                    )}
                    {riskStats.low > 0 && (
                      <span
                        className="seg-low"
                        style={{ width: `${(riskStats.low / riskStats.total) * 100}%` }}
                      />
                    )}
                  </div>
                  <div className="risk-legend">
                    <div>
                      <small>
                        <i className="seg-high" /> Высокий (≥75%)
                      </small>
                      <b>{fmt(riskStats.high)}</b>
                    </div>
                    <div>
                      <small>
                        <i className="seg-mid" /> Средний (45–74%)
                      </small>
                      <b>{fmt(riskStats.mid)}</b>
                    </div>
                    <div>
                      <small>
                        <i className="seg-low" /> Низкий (&lt;45%)
                      </small>
                      <b>{fmt(riskStats.low)}</b>
                    </div>
                  </div>
                </>
              ) : (
                <div className="risk-dist-empty">
                  Запустите анализ во вкладке «Анализ», чтобы получить ранжированный профиль
                  сигналов по уровню риска.
                </div>
              )}
            </section>
          </div>

          {s?.last_run && (
            <section className="latest-run-strip">
              <div>
                <span className="eyebrow">ПОСЛЕДНИЙ АНАЛИЗ</span>
                <b>
                  {fmt(s.last_run.processed_count)} обработано <i>·</i>{' '}
                  {fmt(s.last_run.findings_count)} сигналов
                </b>
                <small>{new Date(s.last_run.started_at).toLocaleString('ru-RU')}</small>
              </div>
              <button className="text-button" onClick={() => onGo('results')}>
                Посмотреть результаты <ArrowRight size={15} />
              </button>
            </section>
          )}
        </>
      )}

      <p className="scope-note">
        <ShieldAlert size={16} />
        Автоматические оценки указывают на признаки подозрительности для выборочного аудита и не
        доказывают злонамеренное отравление.
      </p>

      <details className="history-disclosure">
        <summary>
          История запусков <span>{runs?.length || 0} записей</span>
        </summary>
        <RunsTable runs={runs} />
      </details>
    </>
  )
}

function PanelTitle({ title, note }: any) {
  return (
    <div className="panel-title">
      <div>
        <h2>{title}</h2>
        <span>{note}</span>
      </div>
    </div>
  )
}

function RunsTable({ runs }: any) {
  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            <th>ДАТА И ВРЕМЯ</th>
            <th>МЕТОДЫ</th>
            <th>ОБРАБОТАНО</th>
            <th>СИГНАЛЫ</th>
            <th>ВРЕМЯ</th>
            <th>СОСТОЯНИЕ</th>
          </tr>
        </thead>
        <tbody>
          {runs?.length ? (
            runs.map((r: any) => (
              <tr key={r.id}>
                <td>{new Date(r.started_at).toLocaleString('ru-RU')}</td>
                <td>
                  {(() => {
                    try {
                      return JSON.parse(r.configuration).detectors.map(detectorName).join(', ')
                    } catch {
                      return '—'
                    }
                  })()}
                </td>
                <td>{fmt(r.processed_count)}</td>
                <td>{fmt(r.findings_count)}</td>
                <td>{r.duration ? `${r.duration.toFixed(1)} с` : '—'}</td>
                <td>
                  <Status value={r.status} />
                </td>
              </tr>
            ))
          ) : (
            <tr>
              <td colSpan={6} className="empty-cell">
                Запусков пока нет.
              </td>
            </tr>
          )}
        </tbody>
      </table>
    </div>
  )
}

function Status({ value }: any) {
  const labels: Record<string, string> = {
    valid: 'Корректен',
    duplicate: 'Дубликат',
    corrupt: 'Повреждён',
    pending: 'Не проверено',
    confirmed: 'Подтверждено',
    rejected: 'Отклонено',
    changed_reason: 'Причина изменена',
    deferred: 'Отложено',
    completed: 'Завершён',
    running: 'Выполняется',
    queued: 'В очереди',
    cancelling: 'Остановка…',
    cancelled: 'Отменён',
    failed: 'Ошибка',
    available: 'Доступен',
    experimental: 'Экспериментальный',
  }
  return <span className={`status status-${value}`}>{labels[value] || value || '—'}</span>
}

function DatasetPage({
  project,
  datasetPath,
  setDatasetPath,
  onPickFolder,
  onSave,
  summary: s,
  items,
  onScan,
  busy,
}: any) {
  const total = s?.images?.total || 0
  const classes = Object.entries(s?.class_counts || {}).sort(
    (a: any, b: any) => Number(b[1]) - Number(a[1])
  )
  const maxCount = classes.length ? Math.max(...classes.map((c: any) => Number(c[1]))) : 1
  const scanIssues: any[] = s?.scan_issues || []

  return (
    <>
      <section className="panel path-panel">
        <PanelTitle title="Источник данных" note="Локальный путь · исходные файлы не изменяются" />
        <div className="path-row">
          <div className="path-input">
            <FolderOpen size={16} />
            <input
              value={datasetPath}
              onChange={(e) => setDatasetPath(e.target.value)}
              placeholder="D:\datasets\my-images"
            />
            {onPickFolder && (
              <button className="button secondary compact" onClick={onPickFolder}>
                Выбрать папку…
              </button>
            )}
            <button className="button secondary compact" onClick={onSave}>
              Сохранить
            </button>
          </div>
          <button
            className="button primary"
            onClick={onScan}
            disabled={busy || (!project.dataset_path && !datasetPath.trim())}
          >
            <Activity size={15} />
            {busy ? 'Проверка…' : 'Проверить структуру'}
          </button>
        </div>
        <div className="support-line">
          Поддерживаются ImageFolder (train/class/image, class/image) и файл labels.csv (колонки
          image_path, label).
        </div>
      </section>

      {s?.imbalance_warning && (
        <div className="inline-warning">
          <AlertTriangle size={16} />
          <span>{s.imbalance_warning}</span>
        </div>
      )}

      <div className="metric-grid small-grid">
        {[
          { label: 'ВСЕГО ФАЙЛОВ', value: total, tone: '' },
          { label: 'КЛАССОВ', value: s?.images?.classes || 0, tone: '' },
          {
            label: 'НЕЧИТАЕМЫЕ ФАЙЛЫ',
            value: s?.images?.corrupt || 0,
            tone: s?.images?.corrupt ? 'metric-danger' : '',
          },
          {
            label: 'ПОЛНЫЕ ДУБЛИКАТЫ',
            value: s?.images?.duplicates || 0,
            tone: s?.images?.duplicates ? 'metric-warn' : '',
          },
        ].map((x) => (
          <div className={`metric ${x.tone}`} key={x.label}>
            <div className="metric-top">
              <span>{x.label}</span>
            </div>
            <strong>{fmt(x.value)}</strong>
          </div>
        ))}
      </div>

      <div className="dataset-grid">
        <section className="panel">
          <PanelTitle title="Распределение классов" note="Количество и доля изображений" />
          {classes.length ? (
            <div className="class-list">
              {classes.map(([name, count]: any) => {
                const n = Number(count)
                const share = total > 0 ? ((n / total) * 100).toFixed(1) : '0.0'
                return (
                  <div className="class-row" key={name}>
                    <span title={name}>{name}</span>
                    <div className="class-bar">
                      <i style={{ width: `${Math.max(2, (n / maxCount) * 100)}%` }} />
                    </div>
                    <b>
                      {fmt(n)} <small className="class-share">({share}%)</small>
                    </b>
                  </div>
                )
              })}
            </div>
          ) : (
            <div className="empty-cell">Укажите датасет и запустите проверку.</div>
          )}
        </section>

        <section className="panel">
          <PanelTitle title="Проверка целостности" note="Результаты последнего сканирования" />
          <div className="integrity-list">
            <div>
              <Check size={16} />
              <span>Файл доступен и декодируется</span>
              <b>{fmt(items.filter((i: Item) => i.validation_status === 'valid').length)}</b>
            </div>
            <div className="warn">
              <AlertTriangle size={16} />
              <span>Не удалось декодировать</span>
              <b>{fmt(items.filter((i: Item) => i.validation_status === 'corrupt').length)}</b>
            </div>
            <div className="muted">
              <Layers3 size={16} />
              <span>Полные дубликаты (SHA-256)</span>
              <b>{fmt(items.filter((i: Item) => i.validation_status === 'duplicate').length)}</b>
            </div>
          </div>
          {scanIssues.length > 0 && (
            <details className="issues-disclosure">
              <summary>
                Журнал проблем сканирования <span>{scanIssues.length}</span>
              </summary>
              <div className="issues-list">
                {scanIssues.map((iss, idx) => (
                  <div className="issue-item" key={idx}>
                    <code>{iss.item_path}</code>
                    <span>{iss.detail}</span>
                  </div>
                ))}
              </div>
            </details>
          )}
          <div className="quiet-note">
            <CircleHelp size={15} />
            Сканирование читает файлы и их метаданные в режиме «только чтение».
          </div>
        </section>
      </div>
    </>
  )
}

function AnalysisPage({
  detectors,
  setDetectors,
  contamination,
  setContamination,
  cvFolds,
  setCvFolds,
  modules,
  job,
  onStart,
  onCancel,
  busy,
  runs,
}: any) {
  const toggle = (id: string) =>
    setDetectors((old: string[]) =>
      old.includes(id) ? old.filter((x) => x !== id) : [...old, id]
    )

  const isRunning = job && ['queued', 'running', 'cancelling'].includes(job.status)

  return (
    <>
      <div className="analysis-grid">
        <section className="panel methods-panel">
          <PanelTitle title="Методы обнаружения" note="Выберите проверки для этого запуска" />
          <div className="method-list">
            {modules.map((m: any) => (
              <label
                className={detectors.includes(m.id) ? 'method method-active' : 'method'}
                key={m.id}
              >
                <input
                  type="checkbox"
                  checked={detectors.includes(m.id)}
                  onChange={() => toggle(m.id)}
                />
                <span className="method-check">
                  {detectors.includes(m.id) && <Check size={13} />}
                </span>
                <span className="method-body">
                  <b>
                    {m.name}
                    <Status value={m.state} />
                  </b>
                  <small>{m.description}</small>
                  <em>{m.limitations}</em>
                </span>
              </label>
            ))}
          </div>
        </section>

        <section className="panel settings-panel">
          <PanelTitle title="Настройки запуска" note="Основные параметры" />
          <details className="advanced-settings" open>
            <summary>
              Параметры анализа <b>{cvFolds}-fold · {contamination}%</b>
            </summary>
            <div className="setting-line">
              <label>Число фолдов кросс-валидации (Cleanlab OOF)</label>
              <div className="range-wrap">
                <input
                  type="range"
                  min="2"
                  max="5"
                  value={cvFolds}
                  onChange={(e) => setCvFolds(Number(e.target.value))}
                />
                <b>{cvFolds}</b>
              </div>
              <small>
                Для честной оценки вероятностей без утечки данных рекомендуется 5 фолдов
                (автоматически снижается, если в классе меньше 5 файлов).
              </small>
            </div>
            <div className="setting-line">
              <label>Чувствительность поиска визуальных аномалий (Isolation Forest)</label>
              <div className="range-wrap">
                <input
                  type="range"
                  min="1"
                  max="20"
                  value={contamination}
                  onChange={(e) => setContamination(Number(e.target.value))}
                />
                <b>{contamination}%</b>
              </div>
              <small>Ожидаемая доля визуально нетипичных файлов внутри каждого класса.</small>
            </div>
          </details>

          <p className="analysis-explainer">
            Эмбеддинги ResNet18 кэшируются в SQLite по SHA-256: повторный анализ выполняется за
            считанные секунды.
          </p>

          <div className="run-actions">
            <button
              className="button primary run-button"
              onClick={onStart}
              disabled={busy || isRunning || !detectors.length}
            >
              <Activity size={17} />
              {isRunning ? 'Выполняется…' : busy ? 'Запуск…' : 'Запустить анализ'}
            </button>
            {isRunning && (
              <button className="button danger-outline cancel-button" onClick={onCancel}>
                <Square size={14} />
                Отменить
              </button>
            )}
          </div>

          {job && (
            <div className={job.status === 'failed' ? 'job-card job-failed' : 'job-card'}>
              <div className="job-top">
                <b>
                  {job.status === 'running'
                    ? job.stage || 'Анализ выполняется'
                    : job.status === 'completed'
                      ? 'Последний анализ завершён'
                      : job.status === 'cancelled'
                        ? 'Анализ отменён'
                        : job.status === 'failed'
                          ? 'Ошибка анализа'
                          : 'Анализ в очереди'}
                </b>
                <span>{isRunning && <LoaderCircle className="spin" size={15} />}</span>
              </div>
              {isRunning && (
                <>
                  <div className="progress-track">
                    <i style={{ width: `${job.progress || 0}%` }} />
                  </div>
                  <small>
                    Обработано {fmt(job.processed || 0)} из {fmt(job.processed_count || 0)} ·{' '}
                    {job.progress || 0}%
                  </small>
                </>
              )}
              {job.error && <small>{job.error}</small>}
              {job.status === 'completed' && (
                <small>
                  Обработано {fmt(job.processed_count)}, сигналов {fmt(job.findings_count)}, время{' '}
                  {job.duration?.toFixed(1)} с.
                </small>
              )}
            </div>
          )}
        </section>
      </div>

      <details className="history-disclosure">
        <summary>
          История запусков <span>{runs?.length || 0} записей</span>
        </summary>
        <RunsTable runs={runs} />
      </details>
    </>
  )
}

function ResultsPage({
  page,
  items,
  allItems,
  reviewQueue,
  activeReview,
  currentReview,
  setCurrentReview,
  reviewMode,
  setReviewMode,
  controlMeta,
  onResampleControl,
  resultsPage,
  setResultsPage,
  query,
  setQuery,
  filter,
  setFilter,
  classFilter,
  setClassFilter,
  detectorFilter,
  setDetectorFilter,
  riskFilter,
  setRiskFilter,
  onOpenReview,
  onZoom,
  onReview,
}: any) {
  const [rejecting, setRejecting] = useState(false)
  const [why, setWhy] = useState('')
  const [comment, setComment] = useState('')
  const [sortBy, setSortBy] = useState<'risk' | 'file_name' | 'class_name' | 'status'>('risk')
  const [sortDir, setSortDir] = useState<'desc' | 'asc'>('desc')

  const toggleSort = (col: 'risk' | 'file_name' | 'class_name' | 'status') => {
    if (sortBy === col) {
      setSortDir((d) => (d === 'desc' ? 'asc' : 'desc'))
    } else {
      setSortBy(col)
      setSortDir(col === 'risk' ? 'desc' : 'asc')
    }
    setResultsPage(0)
  }

  useEffect(() => {
    setRejecting(false)
    setWhy('')
    setComment('')
  }, [activeReview?.id])

  // Keyboard shortcuts on Review page
  useEffect(() => {
    if (page !== 'review' || !activeReview) return
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return
      if (e.key === '1' && !rejecting) {
        e.preventDefault()
        onReview(activeReview, 'confirmed')
      } else if (e.key === '2' && !rejecting) {
        e.preventDefault()
        setRejecting(true)
      } else if (e.key === '3' && !rejecting) {
        e.preventDefault()
        onReview(activeReview, 'deferred')
      } else if (e.key === 'ArrowRight') {
        e.preventDefault()
        setCurrentReview((currentReview + 1) % Math.max(1, reviewQueue.length))
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault()
        setCurrentReview(
          (currentReview - 1 + Math.max(1, reviewQueue.length)) % Math.max(1, reviewQueue.length)
        )
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [page, activeReview, rejecting, currentReview, reviewQueue.length, onReview, setCurrentReview])

  const sortedItems = useMemo(() => {
    const arr = [...items]
    const mult = sortDir === 'desc' ? -1 : 1
    arr.sort((a: Item, b: Item) => {
      if (sortBy === 'risk') {
        return ((a.risk ?? -1) - (b.risk ?? -1)) * mult
      }
      if (sortBy === 'file_name') {
        return a.file_name.localeCompare(b.file_name, 'ru') * mult
      }
      if (sortBy === 'class_name') {
        return a.class_name.localeCompare(b.class_name, 'ru') * mult
      }
      const sa = a.review_status || a.validation_status || ''
      const sb = b.review_status || b.validation_status || ''
      return sa.localeCompare(sb, 'ru') * mult
    })
    return arr
  }, [items, sortBy, sortDir])

  const pageSize = 50
  const totalPages = Math.max(1, Math.ceil(sortedItems.length / pageSize))
  const safePage = Math.min(resultsPage, totalPages - 1)
  const pageItems = sortedItems.slice(safePage * pageSize, (safePage + 1) * pageSize)

  const filterLabelMap: Record<string, string> = {
    pending: 'Ждут проверки',
    confirmed: 'Подтверждены',
    rejected: 'Отклонены',
    corrupt: 'Не читаются',
  }
  const riskLabelMap: Record<string, string> = {
    high: 'Высокий (≥75%)',
    medium: 'Средний (45–74%)',
    low: 'Низкий (<45%)',
  }
  const activeChips: { key: string; label: string; clear: () => void }[] = []
  if (query.trim()) {
    activeChips.push({ key: 'q', label: `Поиск: «${query.trim()}»`, clear: () => setQuery('') })
  }
  if (filter !== 'all') {
    activeChips.push({
      key: 'f',
      label: `Статус: ${filterLabelMap[filter] || filter}`,
      clear: () => setFilter('all'),
    })
  }
  if (classFilter !== 'all') {
    activeChips.push({
      key: 'c',
      label: `Класс: ${classFilter}`,
      clear: () => setClassFilter('all'),
    })
  }
  if (detectorFilter !== 'all') {
    activeChips.push({
      key: 'd',
      label: `Метод: ${detectorName(detectorFilter)}`,
      clear: () => setDetectorFilter('all'),
    })
  }
  if (riskFilter !== 'all') {
    activeChips.push({
      key: 'r',
      label: `Приоритет: ${riskLabelMap[riskFilter] || riskFilter}`,
      clear: () => setRiskFilter('all'),
    })
  }

  const clearAllFilters = () => {
    setQuery('')
    setFilter('all')
    setClassFilter('all')
    setDetectorFilter('all')
    setRiskFilter('all')
  }

  return (
    <>
      {page === 'review' && (
        <div className="mode-tabs">
          <button
            className={reviewMode === 'candidates' ? 'mode-tab active' : 'mode-tab'}
            onClick={() => setReviewMode('candidates')}
          >
            Очередь кандидатов ({fmt(items.filter((i: Item) => i.review_status === 'pending').length)})
          </button>
          <button
            className={reviewMode === 'control' ? 'mode-tab active' : 'mode-tab'}
            onClick={() => setReviewMode('control')}
          >
            Контрольная выборка чистых ({fmt(controlMeta.total_unflagged)} всего)
          </button>
          {reviewMode === 'control' && (
            <button className="button secondary compact" onClick={onResampleControl}>
              <RefreshCw size={13} />
              Новая случайная выборка
            </button>
          )}
        </div>
      )}

      <section className="panel result-panel">
        {page === 'results' && (
          <div className="result-toolbar">
            <div className="search-box">
              <Search size={17} />
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Найти файл, класс или предполагаемую метку"
              />
            </div>
            <select
              aria-label="Статус проверки"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
            >
              <option value="all">Все сигналы</option>
              <option value="pending">Ждут проверки</option>
              <option value="confirmed">Подтверждены</option>
              <option value="rejected">Отклонены</option>
              <option value="corrupt">Не читаются</option>
            </select>
            <details className="filter-disclosure">
              <summary>
                <SlidersHorizontal size={15} />
                Фильтры
              </summary>
              <div className="filter-popover">
                <label>
                  Класс
                  <select value={classFilter} onChange={(e) => setClassFilter(e.target.value)}>
                    <option value="all">Все классы</option>
                    {Array.from(new Set<string>(allItems.map((i: Item) => i.class_name)))
                      .sort()
                      .map((c) => (
                        <option key={c} value={c}>
                          {c}
                        </option>
                      ))}
                  </select>
                </label>
                <label>
                  Метод
                  <select
                    value={detectorFilter}
                    onChange={(e) => setDetectorFilter(e.target.value)}
                  >
                    <option value="all">Все методы</option>
                    {Array.from(
                      new Set<string>(allItems.flatMap((i: Item) => i.detectors?.split(',') || []))
                    )
                      .filter(Boolean)
                      .map((d) => (
                        <option key={d} value={d}>
                          {detectorName(d)}
                        </option>
                      ))}
                  </select>
                </label>
                <label>
                  Приоритет
                  <select value={riskFilter} onChange={(e) => setRiskFilter(e.target.value)}>
                    <option value="all">Любой</option>
                    <option value="high">Высокий (от 75%)</option>
                    <option value="medium">Средний (45–74%)</option>
                    <option value="low">Низкий (до 44%)</option>
                  </select>
                </label>
              </div>
            </details>
            <span className="result-count">{fmt(items.length)} объектов</span>
          </div>
        )}

        {page === 'results' && activeChips.length > 0 && (
          <div className="active-chips">
            {activeChips.map((chip) => (
              <button key={chip.key} className="filter-chip" onClick={chip.clear}>
                <span>{chip.label}</span>
                <X size={12} />
              </button>
            ))}
            <button className="clear-chips" onClick={clearAllFilters}>
              Сбросить всё
            </button>
          </div>
        )}

        {page === 'results' ? (
          <>
            <div className="table-scroll">
              <table className="result-table">
                <thead>
                  <tr>
                    <th className="sortable" onClick={() => toggleSort('file_name')}>
                      ИЗОБРАЖЕНИЕ
                      {sortBy === 'file_name' && (
                        <span className="sort-indicator">{sortDir === 'desc' ? '↓' : '↑'}</span>
                      )}
                    </th>
                    <th className="sortable" onClick={() => toggleSort('class_name')}>
                      МЕТКА / ПРОГНОЗ
                      {sortBy === 'class_name' && (
                        <span className="sort-indicator">{sortDir === 'desc' ? '↓' : '↑'}</span>
                      )}
                    </th>
                    <th>ПОЧЕМУ ОТМЕЧЕНО</th>
                    <th>МЕТОД</th>
                    <th className="sortable" onClick={() => toggleSort('risk')}>
                      ПРИОРИТЕТ
                      {sortBy === 'risk' && (
                        <span className="sort-indicator">{sortDir === 'desc' ? '↓' : '↑'}</span>
                      )}
                    </th>
                    <th className="sortable" onClick={() => toggleSort('status')}>
                      СТАТУС
                      {sortBy === 'status' && (
                        <span className="sort-indicator">{sortDir === 'desc' ? '↓' : '↑'}</span>
                      )}
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {pageItems.map((i: Item) => (
                    <tr
                      key={i.id}
                      className="clickable-row"
                      onClick={() => onOpenReview(i)}
                      title="Нажмите, чтобы открыть в режиме проверки"
                    >
                      <td>
                        <div className="file-cell">
                          {i.validation_status === 'corrupt' ? (
                            <div className="corrupt-thumb" title="Файл не удалось декодировать">
                              <AlertTriangle size={17} />
                            </div>
                          ) : (
                            <img src={`${API}/images/${i.id}/preview`} loading="lazy" alt="" />
                          )}
                          <div>
                            <b>{i.file_name}</b>
                            <small title={i.file_path}>{i.file_path}</small>
                          </div>
                        </div>
                      </td>
                      <td>
                        <div className="class-cell">
                          <b>{i.class_name}</b>
                          {i.predicted_label && i.predicted_label !== i.class_name && (
                            <span className="alt-class-pill">
                              → {i.predicted_label}{' '}
                              {i.predicted_prob != null
                                ? `${Math.round(i.predicted_prob * 100)}%`
                                : ''}
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="reason-cell">
                        {i.reasons_list && i.reasons_list.length
                          ? i.reasons_list.join('; ')
                          : i.reasons || validationText(i.validation_status)}
                      </td>
                      <td>
                        <span className="method-pill">{formatDetectors(i.detectors)}</span>
                      </td>
                      <td>
                        <Risk value={i.risk} />
                      </td>
                      <td>
                        <Status value={i.review_status || i.validation_status} />
                      </td>
                    </tr>
                  ))}
                  {!pageItems.length && (
                    <tr>
                      <td colSpan={6} className="empty-cell">
                        Нет объектов по выбранным условиям.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
            {totalPages > 1 && (
              <div className="pager">
                <button
                  className="button secondary compact"
                  disabled={safePage === 0}
                  onClick={() => setResultsPage(safePage - 1)}
                >
                  <ArrowLeft size={14} />
                  Назад
                </button>
                <span>
                  Страница {safePage + 1} из {totalPages}
                </span>
                <button
                  className="button secondary compact"
                  disabled={safePage >= totalPages - 1}
                  onClick={() => setResultsPage(safePage + 1)}
                >
                  Вперёд
                  <ArrowRight size={14} />
                </button>
              </div>
            )}
            <p className="result-footnote">
              Нажмите на любую строку, чтобы открыть изображение в режиме проверки. Приоритет
              объединяет сработавшие методы без сокрытия их отдельных причин.
            </p>
          </>
        ) : (
          <div className="review-layout">
            {activeReview ? (
              <>
                <div
                  className="review-image"
                  onClick={() => activeReview.validation_status !== 'corrupt' && onZoom(activeReview)}
                >
                  {activeReview.validation_status === 'corrupt' ? (
                    <div className="corrupt-preview">
                      <AlertTriangle size={34} />
                      <span>Файл повреждён или не декодируется как изображение</span>
                    </div>
                  ) : (
                    <>
                      <img
                        key={activeReview.id}
                        src={`${API}/images/${activeReview.id}/preview`}
                        alt={activeReview.file_name}
                      />
                      <span className="zoom-hint">
                        <ZoomIn size={14} /> Нажмите для увеличения
                      </span>
                    </>
                  )}
                </div>

                <div className="review-detail" key={activeReview.id}>
                  <div className="review-step">
                    {reviewMode === 'control' ? 'КОНТРОЛЬНЫЙ ПРИМЕР' : 'НАХОДКА'}{' '}
                    {Math.min(currentReview + 1, reviewQueue.length)} / {reviewQueue.length}
                  </div>
                  <h2>{activeReview.file_name}</h2>
                  <div className="review-path">
                    {activeReview.file_path} · {activeReview.width || '?'}×
                    {activeReview.height || '?'} · {fmtSize(activeReview.size)}
                  </div>

                  <div className="label-compare">
                    <div>
                      <span>Метка в датасете</span>
                      <b>
                        {activeReview.class_name}
                        {activeReview.given_prob != null &&
                          ` (${Math.round(activeReview.given_prob * 100)}%)`}
                      </b>
                    </div>
                    <ArrowRight className="compare-arrow" size={16} />
                    <div
                      className={
                        activeReview.predicted_label &&
                        activeReview.predicted_label !== activeReview.class_name
                          ? 'compare-pred'
                          : ''
                      }
                    >
                      <span>Прогноз модели (OOF)</span>
                      <b>
                        {activeReview.predicted_label
                          ? `${activeReview.predicted_label} (${Math.round((activeReview.predicted_prob || 0) * 100)}%)`
                          : 'Совпадает / нет прогноза'}
                      </b>
                    </div>
                  </div>

                  <div className="review-meta-row">
                    <span>
                      Приоритет: <Risk value={activeReview.risk} />
                    </span>
                    <span>
                      Статус: <Status value={activeReview.review_status || activeReview.validation_status} />
                    </span>
                  </div>

                  {activeReview.detections_detail && activeReview.detections_detail.length > 0 ? (
                    <div className="detector-breakdown">
                      {activeReview.detections_detail.map((det: DetectorDetail, idx: number) => (
                        <div className="det-signal" key={`${det.detector_name}-${idx}`}>
                          <div className="det-signal-head">
                            <span>{detectorName(det.detector_name)}</span>
                            <span>{Math.round((det.score || 0) * 100)}%</span>
                          </div>
                          <div>{det.reason}</div>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div className="review-reason">
                      <AlertTriangle size={16} />
                      <span>
                        {activeReview.reasons_list && activeReview.reasons_list.length
                          ? activeReview.reasons_list.join('; ')
                          : reviewMode === 'control'
                            ? 'Объект не отмечен детектором — проверьте, верна ли исходная метка (контроль пропусков).'
                            : activeReview.reasons || validationText(activeReview.validation_status)}
                      </span>
                    </div>
                  )}

                  {!rejecting ? (
                    <>
                      <div className="decision-cards">
                        <button
                          className="decision-card decision-yes"
                          onClick={() => onReview(activeReview, 'confirmed')}
                        >
                          <Check size={18} />
                          <span>
                            <b>На изображении есть проблема</b>
                            <small>Подтвердить ошибку метки, аномалию или дубликат</small>
                          </span>
                          <kbd>1</kbd>
                        </button>
                        <button
                          className="decision-card decision-no"
                          onClick={() => setRejecting(true)}
                        >
                          <X size={18} />
                          <span>
                            <b>Изображение в порядке</b>
                            <small>Отклонить сигнал алгоритма и указать причину</small>
                          </span>
                          <kbd>2</kbd>
                        </button>
                      </div>
                      <button
                        className="defer-action"
                        onClick={() => onReview(activeReview, 'deferred')}
                      >
                        <Clock3 size={15} />
                        Отложить и перейти дальше
                        <kbd>3</kbd>
                      </button>
                    </>
                  ) : (
                    <div className="reject-reason-box">
                      <b>Почему сигнал неверный?</b>
                      <p>Укажите причину, чтобы отличать ложные срабатывания от верных находок.</p>
                      <select autoFocus value={why} onChange={(e) => setWhy(e.target.value)}>
                        <option value="">Выберите причину</option>
                        <option value="Метка соответствует изображению">
                          Метка соответствует изображению
                        </option>
                        <option value="Редкий, но допустимый пример">
                          Редкий, но допустимый пример
                        </option>
                        <option value="Изображение корректное">Изображение корректное</option>
                        <option value="Причина метода не относится к проблеме">
                          Причина метода не относится к проблеме
                        </option>
                        <option value="Другая причина">Другая причина</option>
                      </select>
                      {why === 'Другая причина' && (
                        <textarea
                          value={comment}
                          onChange={(e) => setComment(e.target.value)}
                          placeholder="Коротко опишите причину"
                          rows={2}
                        />
                      )}
                      <div className="reject-actions">
                        <button className="button secondary" onClick={() => setRejecting(false)}>
                          Назад
                        </button>
                        <button
                          className="button primary"
                          disabled={!why || (why === 'Другая причина' && !comment.trim())}
                          onClick={() => onReview(activeReview, 'rejected', why, comment)}
                        >
                          <Check size={16} />
                          Сохранить решение
                        </button>
                      </div>
                    </div>
                  )}

                  <div className="review-nav-row">
                    <button
                      className="next-review"
                      onClick={() =>
                        setCurrentReview(
                          (currentReview - 1 + Math.max(1, reviewQueue.length)) %
                            Math.max(1, reviewQueue.length)
                        )
                      }
                    >
                      <ArrowLeft size={15} /> Предыдущая <kbd>←</kbd>
                    </button>
                    <button
                      className="next-review"
                      onClick={() =>
                        setCurrentReview((currentReview + 1) % Math.max(1, reviewQueue.length))
                      }
                    >
                      <kbd>→</kbd> Следующая <ArrowRight size={15} />
                    </button>
                  </div>
                </div>
              </>
            ) : (
              <div className="review-empty">
                <CheckCheck size={28} />
                <h2>
                  {reviewMode === 'control'
                    ? 'Нет неотмеченных файлов для контроля'
                    : 'Очередь проверена'}
                </h2>
                <p>
                  {reviewMode === 'control'
                    ? 'Запустите сканирование и анализ, чтобы сформировать контрольную выборку.'
                    : 'Новых непроверенных находок нет. Можно проверить контрольную выборку или перейти к отчётам.'}
                </p>
              </div>
            )}
          </div>
        )}
      </section>

      {page === 'review' && (
        <p className="result-footnote">
          Ваше решение хранится отдельно от оценок алгоритма. Горячие клавиши: 1 — подтвердить, 2 —
          отклонить, 3 — отложить, ←/→ — навигация.
        </p>
      )}
    </>
  )
}

function Risk({ value }: { value: number | null | undefined }) {
  const v = value == null ? null : Math.round(value * 100)
  return v == null ? (
    <span className="risk-none">—</span>
  ) : (
    <span className={`risk ${v >= 75 ? 'risk-high' : v >= 45 ? 'risk-mid' : 'risk-low'}`}>
      <i style={{ width: `${v}%` }} />
      <span>{v}%</span>
    </span>
  )
}

function validationText(v: string) {
  return v === 'corrupt'
    ? 'Файл повреждён или не декодируется'
    : v === 'duplicate'
      ? 'Найдено полное совпадение файла (SHA-256)'
      : '—'
}

function ReportsPage({ summary: s, runs, onDownload }: any) {
  return (
    <>
      <div className="report-banner">
        <div>
          <div className="eyebrow">СВОДКА ПРОЕКТА</div>
          <h2>Результаты анализа и выборочного аудита</h2>
          <p>
            Экспортируйте таблицу результатов в CSV или PDF-сводку для пояснительной записки и
            отчётности.
          </p>
        </div>
        <div className="report-buttons">
          <button className="button secondary" onClick={() => onDownload('report.csv')}>
            <ArrowDownToLine size={15} />
            CSV
          </button>
          <button className="button primary" onClick={() => onDownload('report.pdf')}>
            <FileBarChart size={15} />
            PDF
          </button>
        </div>
      </div>

      <div className="metric-grid small-grid">
        {[
          { label: 'ИЗОБРАЖЕНИЯ', value: s?.images?.total, tone: '' },
          {
            label: 'НАЙДЕНО СИГНАЛОВ',
            value: s?.findings,
            tone: s?.findings ? 'metric-warn' : '',
          },
          {
            label: 'ПОДТВЕРЖДЕНО',
            value: s?.reviews?.confirmed,
            tone: s?.reviews?.confirmed ? 'metric-ok' : '',
          },
          { label: 'ОТКЛОНЕНО', value: s?.reviews?.rejected, tone: '' },
        ].map((x) => (
          <div className={`metric ${x.tone}`} key={x.label}>
            <div className="metric-top">
              <span>{x.label}</span>
            </div>
            <strong>{fmt(x.value)}</strong>
          </div>
        ))}
      </div>

      <section className="panel last-run">
        <PanelTitle title="История анализов" note="Сохранённые запуски и их конфигурация" />
        <RunsTable runs={runs} />
      </section>

      <section className="panel export-panel">
        <PanelTitle title="Очищенная копия датасета" note="Исходная папка не изменяется" />
        <p>
          Экспорт создаёт ZIP-архив с исходными файлами и манифестом решений{' '}
          <code>setlens_export.json</code>. Исключаются только файлы, чьё последнее решение —
          «Подтверждено».
        </p>
        <div className="export-meta">
          <span>
            Будет исключено файлов: <b>{fmt(s?.reviews?.confirmed || 0)}</b> из{' '}
            <b>{fmt(s?.images?.total || 0)}</b>
          </span>
        </div>
        <div>
          <button className="button secondary" onClick={() => onDownload('export.zip')}>
            <ArrowDownToLine size={15} />
            Сохранить копию без подтверждённых проблем
          </button>
        </div>
      </section>
    </>
  )
}

function ModulesPage({ modules }: any) {
  return (
    <section className="panel modules-panel">
      <PanelTitle title="Реестр методов" note="Доступность, версия и область применимости" />
      {modules.map((m: any) => (
        <div className="module-row" key={m.id}>
          <div className="module-symbol">
            <Layers3 size={18} />
          </div>
          <div className="module-desc">
            <div>
              <b>{m.name}</b>
              <small>v{m.version}</small>
            </div>
            <p>{m.description}</p>
            {m.limitations && <em>{m.limitations}</em>}
          </div>
          <Status value={m.state} />
        </div>
      ))}
    </section>
  )
}

function SettingsPage({
  project,
  setProject,
  datasetPath,
  setDatasetPath,
  onPickFolder,
  onSave,
  onDelete,
  health,
}: any) {
  return (
    <div className="settings-grid">
      <section className="panel">
        <PanelTitle title="Рабочий проект" note="Локальная конфигурация" />
        <label>
          Название
          <input
            value={project.name}
            onChange={(e) => setProject({ ...project, name: e.target.value })}
          />
        </label>
        <label>
          Путь к датасету
          <div className="modal-path-row">
            <input
              value={datasetPath}
              onChange={(e) => setDatasetPath(e.target.value)}
              placeholder="D:\datasets\my-images"
            />
            {onPickFolder && (
              <button className="button secondary compact" onClick={onPickFolder}>
                Обзор…
              </button>
            )}
          </div>
        </label>
        <div className="support-line">
          Хранилище SQLite и кэш эмбеддингов: <code>{health?.data_dir || '.setlens'}</code>
        </div>
        <button className="button primary" onClick={onSave}>
          Сохранить настройки
        </button>
      </section>

      <section className="panel privacy-panel">
        <PanelTitle title="Обработка данных" note="Локальный режим" />
        <div className="privacy-row">
          <ShieldAlert size={18} />
          <div>
            <b>Без облачной передачи</b>
            <small>Изображения, эмбеддинги и результаты обрабатываются только на этом ПК.</small>
          </div>
        </div>
        <div className="privacy-row">
          <Database size={18} />
          <div>
            <b>Оригиналы не меняются</b>
            <small>Сканирование работает в режиме чтения; очищенная копия создаётся отдельно.</small>
          </div>
        </div>
        <div className="privacy-row">
          <Activity size={18} />
          <div>
            <b>Ошибки отдельных файлов изолированы</b>
            <small>Повреждённые файлы фиксируются в журнале, анализ остальных продолжается.</small>
          </div>
        </div>
        <div className="delete-project">
          <div>
            <b>Удалить проект</b>
            <small>Удалятся служебные результаты проекта. Файлы датасета останутся на месте.</small>
          </div>
          <button className="button danger-outline" onClick={onDelete}>
            <Trash2 size={15} />
            Удалить
          </button>
        </div>
      </section>
    </div>
  )
}
