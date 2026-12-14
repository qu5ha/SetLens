$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $root '.venv\Scripts\python.exe'
$nodeDir = Join-Path $root '.tools\node-v24.22.3-win-x64'

if (!(Test-Path $python)) { throw 'Python .venv не найден. Выполните .\.tools\uv\uv.exe sync' }
if (!(Test-Path (Join-Path $root 'models\resnet18_features.onnx'))) {
    throw 'Не найдена модель models\resnet18_features.onnx. Сначала выполните scripts\export_resnet18_onnx.py'
}

$running = Get-Process -Name 'SetLens' -ErrorAction SilentlyContinue
if ($running) {
    Write-Host '[0/3] Остановка запущенного процесса SetLens.exe перед пересборкой...' -ForegroundColor Yellow
    Stop-Process -Name 'SetLens' -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 2
}

Write-Host '[1/3] Генерация иконки и сборка React UI (dist/)...' -ForegroundColor Cyan
& $python (Join-Path $root 'scripts\make_icon.py')
if ($LASTEXITCODE -ne 0) { throw "Ошибка генерации иконки (код $LASTEXITCODE)" }
$env:PATH = $nodeDir + ';' + $env:PATH
& (Join-Path $nodeDir 'npm.cmd') run build
if ($LASTEXITCODE -ne 0) { throw "Ошибка сборки фронтенда (код $LASTEXITCODE)" }

Write-Host '[2/3] Сборка SetLens.exe через PyInstaller (onedir)...' -ForegroundColor Cyan
$releaseDir = Join-Path $root 'release'
& $python -m PyInstaller --noconfirm --clean --distpath $releaseDir (Join-Path $root 'SetLens.spec')
if ($LASTEXITCODE -ne 0) { throw "Ошибка PyInstaller (код $LASTEXITCODE)" }

Remove-Item -Recurse -Force (Join-Path $root 'build') -ErrorAction SilentlyContinue

$exe = Join-Path $releaseDir 'SetLens\SetLens.exe'
if (!(Test-Path $exe)) { throw 'Сборка завершилась без создания SetLens.exe' }
Write-Host "[3/3] Готово! Настольное приложение собрано: $exe" -ForegroundColor Green
