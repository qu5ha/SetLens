import { Badge, Button, Card, Field, Input, Modal } from './ui'

export interface NewProjectModalProps {
  open: boolean
  name: string
  path: string
  creating: boolean
  hasDesktopBridge: boolean
  onNameChange: (value: string) => void
  onPathChange: (value: string) => void
  onPickFolder: () => void
  onClose: () => void
  onSubmit: () => void
}

export function NewProjectModal({
  open,
  name,
  path,
  creating,
  hasDesktopBridge,
  onNameChange,
  onPathChange,
  onPickFolder,
  onClose,
  onSubmit,
}: NewProjectModalProps) {
  const canSubmit = Boolean(name.trim())

  return (
    <Modal
      open={open}
      onClose={onClose}
      closeOnEsc={false}
      size="lg"
      title="Новый проект"
      subtitle="Создайте проект аудита и при желании сразу подключите папку датасета"
      footer={
        <>
          <Button variant="secondary" size="md" onClick={onClose}>
            Отмена
          </Button>
          <Button
            variant="primary"
            size="md"
            loading={creating}
            disabled={!canSubmit}
            onClick={onSubmit}
          >
            {path.trim() ? 'Создать и проверить' : 'Создать проект'}
          </Button>
        </>
      }
    >
      <div className="ui-two-col">
        <div className="ui-two-col__main">
          <Card title="Основные сведения">
            <div className="modal-stack">
              <Field label="Название проекта" htmlFor="new-project-name">
                <Input
                  id="new-project-name"
                  autoFocus
                  value={name}
                  onChange={(e) => onNameChange(e.target.value)}
                  placeholder="Например, Аудит датасета цветов"
                  onKeyDown={(e) => e.key === 'Enter' && canSubmit && onSubmit()}
                />
              </Field>

              <Field
                label="Папка датасета (необязательно)"
                htmlFor="new-project-path"
                hint="Подпапки по классам (ImageFolder) или таблица labels.csv"
              >
                <div className="inline-row">
                  <Input
                    id="new-project-path"
                    mono
                    value={path}
                    onChange={(e) => onPathChange(e.target.value)}
                    placeholder="D:\datasets\my-images"
                    onKeyDown={(e) => e.key === 'Enter' && canSubmit && onSubmit()}
                  />
                  {hasDesktopBridge && (
                    <Button variant="secondary" size="lg" onClick={onPickFolder}>
                      Обзор…
                    </Button>
                  )}
                </div>
              </Field>
            </div>
          </Card>
        </div>

        <div className="ui-two-col__side">
          <Card title="Режим работы">
            <div className="meta-stack">
              <div className="meta-row">
                <span>Доступ к файлам</span>
                <Badge tone="ok">Только чтение</Badge>
              </div>
              <p className="meta-note">
                SetLens не переименовывает, не перемещает и не удаляет исходные снимки. Все
                результаты и вердикты сохраняются в локальной базе SQLite.
              </p>
              <div className="meta-row">
                <span>Форматы</span>
                <span className="meta-mono">JPG, PNG, BMP, WEBP, TIFF</span>
              </div>
              <div className="meta-row">
                <span>Действие</span>
                <span>{path.trim() ? 'Создание + скан и ML' : 'Пустой проект'}</span>
              </div>
            </div>
          </Card>
        </div>
      </div>
    </Modal>
  )
}
