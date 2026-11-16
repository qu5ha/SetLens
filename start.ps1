$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $root '.venv\Scripts\python.exe'
$nodeDir = Join-Path $root '.tools\node-v24.22.3-win-x64'
$node = Join-Path $nodeDir 'node.exe'
if (!(Test-Path $python) -or !(Test-Path $node)) { throw 'Инструменты не установлены. Выполните команды из README.md.' }
& $python (Join-Path $root 'scripts\create_demo_dataset.py') | Out-Null
$env:PATH = $nodeDir + ';' + $env:PATH
$dataDir = Join-Path $root '.setlens'
New-Item -ItemType Directory -Path $dataDir -Force | Out-Null
$apiLog = Join-Path $dataDir 'api.log'
$uiLog = Join-Path $dataDir 'ui.log'
$backend = Start-Process -FilePath $python -ArgumentList @('-m','uvicorn','backend.main:app','--host','127.0.0.1','--port','8000') -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput $apiLog -RedirectStandardError (Join-Path $dataDir 'api-error.log')
$viteCli = Join-Path $root 'node_modules\vite\bin\vite.js'
$frontend = Start-Process -FilePath $node -ArgumentList @($viteCli,'--host','127.0.0.1','--port','5173','--strictPort') -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput $uiLog -RedirectStandardError (Join-Path $dataDir 'ui-error.log')
Set-Content -Path (Join-Path $dataDir 'processes.json') -Value (@{backend=$backend.Id;frontend=$frontend.Id}|ConvertTo-Json) -Encoding UTF8
Start-Sleep -Seconds 3
Start-Process 'http://127.0.0.1:5173'
Write-Host 'SetLens открыт в браузере: http://127.0.0.1:5173' -ForegroundColor Green
