# Windows equivalent of the Makefile (make is not installed on this machine).
# Usage: .\tasks.ps1 test | lint | train | up | down
param([Parameter(Mandatory = $true)][ValidateSet('test', 'lint', 'train', 'up', 'down')][string]$Task)

$env:PYTHONPATH = 'src'
$py = if ($env:PYTHON) { $env:PYTHON } else { 'python' }
$docker = 'C:\Users\Abdullah\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe'

switch ($Task) {
    'test'  { & $py -m pytest }
    'lint'  { & $py -m ruff check src tests }
    'train' { & $py -m nvda.cli train }
    'up'    { & $docker compose up --build -d }
    'down'  { & $docker compose down }
}
exit $LASTEXITCODE
