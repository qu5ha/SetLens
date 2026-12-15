Next ID: SL-013

# SetLens — Технический бэклог задач (`docs/BACKLOG.md`)

- **SL-001 — Сводный сравнительный бенчмарк для Главы 3 ВКР.**
  Скрипт воспроизводимого прогона сравнения «гистограммы + k-NN» vs «`ResNet18 96×96`» vs «`ResNet18 224×224 + L2Norm + Cleanlab`» в режиме строгого Read-Only на датасетах с замерами `Precision`, `Recall`, `F1`, времени выполнения и пикового потребления ОЗУ на CPU; выгрузка сводных таблиц и графиков.

- **SL-002 — Чистовая пояснительная записка ВКР.**
  Обновление и сборка глав пояснительной записки из `docs/` под актуальную архитектуру `SetLens v0.3.x` (`backend/features.py`, `backend/ood.py`, `backend/main.py`, Tri-Pane Studio), диаграммы IDEF0/UML и результаты бенчмарка `SL-001`.

- **SL-003 — Опциональный эксперимент с Backdoor-триггерами (`BadNets`).**
  Изолированный Read-Only эксперимент с инъекцией патч-триггера `BadNets` и замером чувствительности текущих детекторов (`label_quality`, `ood`, `visual_anomaly`) для раздела ограничений и границ применимости в ВКР.

- **SL-004 — Модуль аудита текстовых датасетов (`NLP`).**
  Новый модуль в `backend/` для загрузки `CSV/JSONL` (`text`, `label`), локального извлечения ONNX-эмбеддингов (`MiniLM`/`E5`) с кэшем в SQLite, `5-fold OOF Cleanlab` и поиска дубликатов; подключение вкладки «Текст» в `src/` по `DESIGN.md` + тесты `pytest`.

- **SL-005 — Модуль аудита аудио-датасетов (`Audio`).**
  Новый модуль в `backend/` для проверки целостности дорожек (`WAV/FLAC/MP3`), детекции тишины/клиппинга, локальных аудио-эмбеддингов и поиска ошибок разметки; подключение вкладки «Аудио» в `src/` по `DESIGN.md` + тесты `pytest`.

- **SL-006 — Исправление определения класса в `<class>/train/*` и обрезки OOD-метки в `report.pdf`.**
  В `backend/main.py`: исправить no-op в `discover_images_detailed` (`cls = parts[-2]` → `parts[-3]` при структуре `<class>/train/<file>`) и расширить/перенести колонку `cls_str[:30]` в `report_pdf`, чтобы метка `<class> -> вне тематики (OOD)` не обрезалась. Добавить регрессионные тесты в `tests/test_app.py`.

- **SL-007 — Устранение просадки `Cleanlab F1` после `Letterbox` (гибридный препроцессинг + новая версия кэша).**
  В `backend/features.py`: оценить и внедрить гибридный препроцессинг (например, усреднение L2-эмбеддингов `Letterbox + CenterCrop` или адаптивный `Letterbox` для вытянутых кадров), чтобы вернуть точность на `demo_dataset` (просадка `84.6% → 71.4%`) и цветочных наборах без потери краёв вытянутых фото; обновить `MODEL_NAME_ONNX` в SQLite-кэше и подтвердить тестом в `tests/test_app.py` и контрольным замером.

- **SL-008 — Защита от параллельного запуска анализа проекта и замена `window.confirm` на UI-модалку.**
  В `backend/main.py`: запретить одновременный запуск двух `analyze_job` на один `project_id` (`409 Conflict` или отмена/блокировка) и ограничить рост in-memory словаря `run_jobs`. В `src/App.tsx`: заменить нативный `confirm(...)` при удалении проекта на стилизованный `Modal` из `src/components/ui/` с поддержкой светлой/тёмной тем (`DESIGN.md`) + `pytest` на защиту от дубля запуска.

- **SL-009 — Серверная пагинация галереи и таблицы через `/images/paged`.**
  Перевести `src/App.tsx` с `GET /api/projects/{pid}/images?limit=5000` на уже существующий серверный эндпоинт `/api/projects/{pid}/images/paged` (с фильтрами `q`, `detector`, `status`, `class_name`, `limit`, `offset`), устранив тихую обрезку датасетов свыше 5 000 изображений; проверить `pytest` и сборку `.tools\node-v24.22.3-win-x64\npm.cmd run build`.

- **SL-010 — Расширение покрытия `pytest` и стабилизация конфигурации сборки.**
  В `tests/test_app.py`: добавить тесты для `POST /api/runs/{rid}/cancel`, `GET /api/images/{id}/preview` (EXIF, `422` на битый файл, path traversal), `PATCH/DELETE /api/projects/{pid}` (каскадное удаление в SQLite без изменения датасета), `export.zip?exclude=confirmed_and_changed` и крайних случаев `labels.csv` (`;`-разделитель, пропавшие файлы, дубли строк, `imbalance_warning`). В `SetLens.spec`: убрать несуществующий hidden import `sklearn.neighbors._typedefs`; в `package.json`: зафиксировать конкретные версии зависимостей вместо `"latest"` для воспроизводимой офлайн-сборки.

- **SL-011 — Декомпозиция фронтенда `src/App.tsx` на модульные компоненты.**
  Разбить `src/App.tsx` (~1 987 строк) на изолированные компоненты в `src/components/` (`Sidebar`, `Stage`, `Inspector`, `SummaryPanel`) без изменения визуального дизайна и поведения по `DESIGN.md`; проверить сборку `.tools\node-v24.22.3-win-x64\npm.cmd run build` и обе темы (`light` и `dark`).

- **SL-012 — Декомпозиция бэкенда `backend/main.py` на отдельные модули.**
  Вынести из `backend/main.py` (~1 616 строк) сканер датасетов (`ImageFolder` / `labels.csv`), генерацию отчётов (`report.pdf` / `report.csv`) и экспорт (`export.zip`) в отдельные модули в `backend/` с сохранением всех API-контрактов, инвариантов Read-Only/SQLite и прогоном `.\.venv\Scripts\python.exe -m pytest -v`.
