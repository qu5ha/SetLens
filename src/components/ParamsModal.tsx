import { Play, Trash2 } from 'lucide-react'
import type { DetectorModule, Project } from '../types'
import { Badge, Button, Card, Field, Input, Modal } from './ui'

const FALLBACK_MODULES: DetectorModule[] = [
  {
    id: 'label_quality',
    name: 'Подмена меток (Cleanlab)',
    description: 'ResNet18 224×224 + L2Norm + 5-fold OOF LogisticRegression.',
  },
  {
    id: 'ood',
    name: 'Вне тематики (Deep k-NN OOD)',
    description: 'Двойное косинусное расстояние k-NN для чужеродных изображений.',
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

export interface ParamsModalProps {
  open: boolean
  project: Project | null
  datasetPath: string
  modules: DetectorModule[]
  detectors: string[]
  cvFolds: number
  contamination: number
  isRunning: boolean
  hasDesktopBridge: boolean
  onDatasetPathChange: (value: string) => void
  onPickFolder: () => void
  onToggleDetector: (id: string) => void
  onCvFoldsChange: (value: number) => void
  onContaminationChange: (value: number) => void
  onRemoveProject: () => void
  onClose: () => void
  onApplyAndRun: () => void
}

export function ParamsModal({
  open,
  project,
  datasetPath,
  modules,
  detectors,
  cvFolds,
  contamination,
  isRunning,
  hasDesktopBridge,
  onDatasetPathChange,
  onPickFolder,
  onToggleDetector,
  onCvFoldsChange,
  onContaminationChange,
  onRemoveProject,
  onClose,
  onApplyAndRun,
}: ParamsModalProps) {
  if (!project) return null
  const list = modules.length ? modules : FALLBACK_MODULES

  return (
    <Modal
      open={open}
      onClose={onClose}
      closeOnEsc={false}
      size="lg"
      title="Параметры проверки и проекта"
      subtitle={project.name}
      footer={
        <>
          <Button variant="secondary" size="md" onClick={onClose}>
            Закрыть
          </Button>
          <Button
            variant="primary"
            size="md"
            disabled={isRunning || !detectors.length || !datasetPath.trim()}
            onClick={onApplyAndRun}
          >
            <Play size={13} /> Применить и проверить
          </Button>
        </>
      }
    >
      <div className="ui-two-col">
        <div className="ui-two-col__main">
          <Card title="Источник датасета">
            <Field
              label="Путь к папке датасета"
              htmlFor="params-dataset-path"
              hint="Исходные файлы открываются в режиме «только чтение»"
            >
              <div className="inline-row">
                <Input
                  id="params-dataset-path"
                  mono
                  value={datasetPath}
                  onChange={(e) => onDatasetPathChange(e.target.value)}
                  placeholder="D:\datasets\my-images"
                />
                {hasDesktopBridge && (
                  <Button variant="secondary" size="lg" onClick={onPickFolder}>
                    Обзор…
                  </Button>
                )}
              </div>
            </Field>
          </Card>

          <Card
            title="Методы обнаружения"
            description="Выберите детекторы, которые запустятся при проверке"
          >
            <div className="detector-list">
              {list.map((m) => (
                <label
                  className={`check-card ${detectors.includes(m.id) ? 'on' : ''}`}
                  key={m.id}
                >
                  <input
                    type="checkbox"
                    checked={detectors.includes(m.id)}
                    onChange={() => onToggleDetector(m.id)}
                  />
                  <div>
                    <b>{m.name}</b>
                    <small>{m.description}</small>
                  </div>
                </label>
              ))}
              {!detectors.length && (
                <span className="ui-field__error" role="alert">
                  Включите хотя бы один метод обнаружения.
                </span>
              )}
            </div>
          </Card>
        </div>

        <div className="ui-two-col__side">
          <Card title="Параметры моделей">
            <div className="modal-stack">
              <Field
                label="Фолды кросс-валидации (Cleanlab OOF)"
                htmlFor="params-cv-folds"
                hint="Больше фолдов — точнее вероятности, но чуть дольше расчёт"
              >
                <div className="range-line">
                  <input
                    id="params-cv-folds"
                    type="range"
                    min="2"
                    max="5"
                    value={cvFolds}
                    onChange={(e) => onCvFoldsChange(Number(e.target.value))}
                  />
                  <b>{cvFolds}</b>
                </div>
              </Field>

              <Field
                label="Чувствительность Isolation Forest"
                htmlFor="params-contamination"
                hint="Ожидаемая доля визуальных выбросов внутри класса"
              >
                <div className="range-line">
                  <input
                    id="params-contamination"
                    type="range"
                    min="1"
                    max="20"
                    value={contamination}
                    onChange={(e) => onContaminationChange(Number(e.target.value))}
                  />
                  <b>{contamination}%</b>
                </div>
              </Field>
            </div>
          </Card>

          <Card title="Управление проектом">
            <div className="meta-stack">
              <div className="meta-row">
                <span>Исходные файлы</span>
                <Badge tone="ok">Read-Only</Badge>
              </div>
              <div className="danger-zone">
                <div>
                  <b>Удалить проект</b>
                  <small>Удалятся только метаданные в SQLite. Папка датасета не затронется.</small>
                </div>
                <Button variant="danger" size="sm" onClick={onRemoveProject}>
                  <Trash2 size={13} /> Удалить
                </Button>
              </div>
            </div>
          </Card>
        </div>
      </div>
    </Modal>
  )
}
