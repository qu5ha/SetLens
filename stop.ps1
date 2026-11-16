$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$file = Join-Path $root '.setlens\processes.json'
if (Test-Path $file) {
  $processes = Get-Content -Raw $file | ConvertFrom-Json
  foreach ($id in @($processes.backend,$processes.frontend)) { if ($id) { Stop-Process -Id $id -Force -ErrorAction SilentlyContinue } }
  $rootPattern = [regex]::Escape((Split-Path -Parent $MyInvocation.MyCommand.Path))
  Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match $rootPattern -and (($_.CommandLine -match 'uvicorn backend\.main:app') -or ($_.CommandLine -match 'vite\.js' -and $_.CommandLine -match '--host 127\.0\.0\.1')) } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
  Write-Host 'SetLens остановлен.'
} else { Write-Host 'Список процессов SetLens не найден.' }
