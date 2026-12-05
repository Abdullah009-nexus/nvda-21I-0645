# Windows equivalent of the Makefile (make is not installed on this machine).
# Usage: .\tasks.ps1 test | test-local | lint | train | train-local | up | down
# test and train run inside the deployment image; the -local variants use the venv.
param([Parameter(Mandatory = $true)][ValidateSet('test', 'test-local', 'lint', 'train', 'train-local', 'up', 'down')][string]$Task)

$env:PYTHONPATH = 'src'
$py = if ($env:PYTHON) { $env:PYTHON } else { 'python' }
$docker = 'C:\Users\Abdullah\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe'

switch ($Task) {
    'test'  { & $docker compose run --rm --no-deps app python -m pytest -q }
    'test-local' { & $py -m pytest }
    'lint'  { & $py -m ruff check src tests }
    'train' { & $docker compose run --rm --no-deps app python -m nvda.cli train --data /data/nvda.csv }
    'train-local' { & $py -m nvda.cli train }
    'up'    { & $docker compose up --build -d }
    'down'  { & $docker compose down }
}
exit $LASTEXITCODE

