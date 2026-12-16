$ErrorActionPreference = 'Stop'
$devRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = Split-Path -Parent $devRoot
$python = Join-Path $devRoot '.venv\Scripts\python.exe'
$nodeDir = Join-Path $devRoot '.tools\node-v24.22.3-win-x64'

if (!(Test-Path $python)) { throw 'Python .venv не найден. Выполните .\dev\.tools\uv\uv.exe sync в папке dev\' }
if (!(Test-Path (Join-Path $devRoot 'models\resnet18_features.onnx'))) {
    throw 'Не найдена модель dev\models\resnet18_features.onnx. Сначала выполните scripts\export_resnet18_onnx.py'
}

$running = Get-Process -Name 'SetLens' -ErrorAction SilentlyContinue
if ($running) {
    Write-Host '[0/3] Остановка запущенного процесса SetLens.exe перед пересборкой...' -ForegroundColor Yellow
    Stop-Process -Name 'SetLens' -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 2
}

Write-Host '[1/3] Генерация иконки и сборка React UI (dev\dist\)...' -ForegroundColor Cyan
& $python (Join-Path $devRoot 'scripts\make_icon.py')
if ($LASTEXITCODE -ne 0) { throw "Ошибка генерации иконки (код $LASTEXITCODE)" }
$env:PATH = $nodeDir + ';' + $env:PATH
Push-Location $devRoot
try {
    & (Join-Path $nodeDir 'npm.cmd') run build
    if ($LASTEXITCODE -ne 0) { throw "Ошибка сборки фронтенда (код $LASTEXITCODE)" }

    Write-Host '[2/3] Сборка автономного приложения SetLens\SetLens.exe (PyInstaller)...' -ForegroundColor Cyan
    & $python -m PyInstaller --noconfirm --clean --distpath $repoRoot --workpath (Join-Path $devRoot 'build') (Join-Path $devRoot 'SetLens.spec')
    if ($LASTEXITCODE -ne 0) { throw "Ошибка PyInstaller (код $LASTEXITCODE)" }
} finally {
    Pop-Location
}

Remove-Item -Recurse -Force (Join-Path $devRoot 'build') -ErrorAction SilentlyContinue

$appDir = Join-Path $repoRoot 'SetLens'
$exe = Join-Path $appDir 'SetLens.exe'
if (!(Test-Path $exe)) { throw 'Сборка завершилась без создания SetLens\SetLens.exe' }

$readmeContent = @"
SetLens — Локальная студия аудита датасетов компьютерного зрения
================================================================

Запуск:
  Откройте SetLens.exe двойным кликом. Установка Python или интернет не требуются.

Состав папки:
  SetLens.exe   — исполняемый файл приложения
  modules\      — встроенные библиотеки, интерфейс и ONNX-модель ResNet18

Хранение данных:
  База проектов, кэш признаков и решения аудитора сохраняются локально в:
  %LOCALAPPDATA%\SetLens\setlens.sqlite3
  Исходные папки датасетов открываются без необратимого удаления файлов.
"@
Set-Content -Path (Join-Path $appDir 'README.txt') -Value $readmeContent -Encoding UTF8

Write-Host "[3/3] Готово! Приложение собрано: $exe" -ForegroundColor Green
