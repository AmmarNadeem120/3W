<#
One-file reproduction: sets up what is missing, reruns the explorer and report experiments, refreshes the
results in docs/, rebuilds the explorer data and opens docs/explorer/index.html.

Run it by double-clicking reproduce.bat in the repository root, or from PowerShell:

  powershell -ExecutionPolicy Bypass -File src/reproduce.ps1

Prerequisites (see SETUP.md): Windows, an NVIDIA CUDA GPU, and internet access.
The Python runtimes are set up locally under external/ on the first run.

Every experiment writes under runs/. Before refreshing docs/, the script compares each fresh
output with the committed copy and prints REPRODUCED or DIFFERS for each file (timings and
file digests excluded). The comparison is also saved in runs/reproduce.log.
-Resume skips completed steps. -Retime refreshes the timings even with -Resume.
-NoOpen leaves the browser closed.

AI assistance: Claude (Anthropic) wrote this pipeline from the project's documented commands.
#>
param(
    [string]$Modern = '.venv/Scripts/python.exe',
    [string]$Replay = 'external/3w-benchmark2-legacy/python36-replay/python.exe',
    [string]$Fernandes = 'external/3w-fernandes-replay/python.exe',
    [string]$PythonPath = '',
    [switch]$Resume,
    [switch]$Retime,
    [switch]$NoOpen
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$env:PYTHONNOUSERSITE = '1'
Set-Location (Split-Path $PSScriptRoot -Parent)
$localModern = -not $PSBoundParameters.ContainsKey('Modern')
$localReplay = -not $PSBoundParameters.ContainsKey('Replay')
$localFernandes = -not $PSBoundParameters.ContainsKey('Fernandes')
if (-not $PythonPath) { $PythonPath = (Resolve-Path src).Path }
function Absolute([string]$path) { if ([IO.Path]::IsPathRooted($path)) { $path } else { Join-Path (Get-Location).Path $path } }
$Modern = Absolute $Modern; $Replay = Absolute $Replay; $Fernandes = Absolute $Fernandes
$real = 'data/raw/3w-benchmark2/data'
$sim = 'data/raw/3w-benchmark2-simulated/data'
$dataset = 'external/3w_dataset'
$legacy = 'external/3w-benchmark2-legacy'
$fernandesDir = 'external/3w-fernandes-replay'
$vargasNotebook = "$legacy/downloads/demo_2_benchmark_anomaly_detection.ipynb"
$fernandesNotebook = "$fernandesDir/fernandes.ipynb"
$fernandesScores = "$fernandesDir/published_scores.csv"
New-Item -ItemType Directory -Force runs, runs/3w-prediction-latency, runs/3w-sampler-overlap | Out-Null
$log = 'runs/reproduce.log'
if (-not $Resume) { Set-Content -Path $log -Value "started $(Get-Date)" -Encoding utf8 }

function Say([string]$text) {
    Write-Host $text
    # Retry briefly if another program is reading the log at the same moment.
    for ($attempt = 0; $attempt -lt 50; $attempt++) {
        try { Add-Content $log $text -Encoding utf8 -ErrorAction Stop; return } catch { Start-Sleep -Milliseconds 200 }
    }
}

function Native([string]$exe, [string[]]$arguments) {
    $previous = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    & $exe @arguments 2>&1 | ForEach-Object { Say "$_" }
    $code = $LASTEXITCODE; $ErrorActionPreference = $previous
    if ($code -ne 0) { throw "$exe $($arguments -join ' ') failed (exit $code); see $log" }
}

function Download([string]$url, [string]$path) {
    Say "download $url"
    New-Item -ItemType Directory -Force (Split-Path $path -Parent) | Out-Null
    $part = "$path.download"
    Invoke-WebRequest -Uri $url -OutFile $part -UseBasicParsing
    Move-Item -LiteralPath $part -Destination $path -Force
}

function Raw-GitHub([string]$url) { $url.Replace('github.com', 'raw.githubusercontent.com').Replace('/blob/', '/') }

function Sha256([string]$path) {
    $stream = [IO.File]::OpenRead((Absolute $path))
    $hasher = [Security.Cryptography.SHA256]::Create()
    try { return [BitConverter]::ToString($hasher.ComputeHash($stream)).Replace('-', '').ToLowerInvariant() }
    finally { $hasher.Dispose(); $stream.Dispose() }
}

function Get-BootstrapPython {
    # Astral's x64 Windows distribution includes venv and ensurepip.
    $runtime = 'external/python-3.12.14'
    $python = Join-Path $runtime 'python/python.exe'
    $ready = Join-Path $runtime '.ready'
    if ((Test-Path -LiteralPath $python) -and (Test-Path -LiteralPath $ready)) {
        return (Absolute $python)
    }

    $asset = 'cpython-3.12.14+20260924-x86_64-pc-windows-msvc-install_only_stripped.tar.gz'
    $digest = 'c5bf8edfe858c1df9891be498b5bbc8761d383df5b9790658b088fea4870433a'
    $archive = Join-Path 'external/downloads' $asset
    if (-not (Test-Path -LiteralPath $archive) -or (Sha256 $archive) -ne $digest) {
        $url = "https://github.com/astral-sh/python-build-standalone/releases/download/20260924/$asset"
        Download $url $archive
    }
    if ((Sha256 $archive) -ne $digest) { throw "Unexpected downloaded hash for $asset" }

    $tar = (Get-Command tar.exe -ErrorAction Stop).Source
    New-Item -ItemType Directory -Force $runtime | Out-Null
    Native $tar @('-xzf', (Absolute $archive), '-C', (Absolute $runtime))
    Native (Absolute $python) @('-c', "import sys; assert sys.version_info[:3] == (3, 12, 14) and sys.maxsize > 2**32")
    New-Item -ItemType File -Force $ready | Out-Null
    return (Absolute $python)
}

# ---------------------------------------------------------------- setup (first run only)
Say '== setup'
$cudaRequired = 'Full reproduction requires an NVIDIA GPU and a driver compatible with CUDA 12.4. To view the saved results without CUDA, open docs/explorer/index.html.'
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { throw $cudaRequired }

if (-not (Test-Path $Modern)) {
    if (-not $localModern) { throw "Modern environment not found at $Modern" }
    Say 'creating .venv (Python 3.12)'
    Native (Get-BootstrapPython) @('-m', 'venv', '.venv')
}
$installFingerprint = "$(Sha256 'requirements.txt'):$(Sha256 'pyproject.toml')"
$modernReady = '.venv/.requirements-sha256'
if ($localModern -and (-not (Test-Path $modernReady) -or (Get-Content $modernReady -Raw).Trim() -ne $installFingerprint)) {
    Say 'installing requirements.txt (CUDA build of PyTorch)'
    Native $Modern @('-m', 'pip', 'install', '-r', 'requirements.txt')
    Set-Content -Path $modernReady -Value $installFingerprint -Encoding ascii
}
$env:PYTHONPATH = $PythonPath
Native $Modern @('-c', "import torch, sys; assert torch.cuda.is_available(), '$cudaRequired'; print('modern python', sys.version.split()[0], 'torch', torch.__version__, torch.cuda.get_device_name(0))")

$source = Get-Content data/3w_source.json -Raw | ConvertFrom-Json
$upstream = ($source.repository -replace '\.git$', '' -replace 'github.com', 'raw.githubusercontent.com') + "/$($source.commit)"
foreach ($asset in @($source.notebook) + @($source.archive_volumes)) {
    $path = "$dataset/$($asset.path)"
    if (-not (Test-Path $path) -or (Sha256 $path) -ne $asset.sha256) {
        Download "$upstream/$($asset.path)" $path
    }
    if ((Sha256 $path) -ne $asset.sha256) {
        throw "Unexpected downloaded hash for $($asset.path)"
    }
}
$realReady = 'data/raw/3w-benchmark2/.ready'
$simReady = 'data/raw/3w-benchmark2-simulated/.ready'
if (-not (Test-Path $realReady) -or -not (Test-Path $real)) {
    Native $Modern @('data/prepare_dataset.py', "$dataset/data/data.7z")
    New-Item -ItemType File -Force $realReady | Out-Null
}
if (-not (Test-Path $simReady) -or -not (Test-Path $sim)) {
    Native $Modern @('data/prepare_dataset.py', "$dataset/data/data.7z", '--simulated')
    New-Item -ItemType File -Force $simReady | Out-Null
}

$env:PYTHONPATH = ''
if ($localReplay) {
    Native $Modern @('src/replays/setup_windows.py', 'vargas', "$legacy/python36-replay")
}
if (-not (Test-Path $Replay)) { throw "Vargas environment not found at $Replay" }
if (-not (Test-Path $vargasNotebook)) {
    New-Item -ItemType Directory -Force "$legacy/downloads" | Out-Null
    Copy-Item "$dataset/$($source.notebook.path)" $vargasNotebook
}
if (-not (Test-Path "$legacy/stac/nonparametric_tests.py")) {
    New-Item -ItemType Directory -Force "$legacy/stac" | Out-Null
    Download 'https://raw.githubusercontent.com/citiususc/stac/afb5889c1952b52f27f78baf2061320ca075aa18/stac/nonparametric_tests.py' "$legacy/stac/nonparametric_tests.py"
}
if ($localFernandes) {
    Native $Modern @('src/replays/setup_windows.py', 'fernandes', $fernandesDir)
}
if (-not (Test-Path $Fernandes)) { throw "Fernandes environment not found at $Fernandes" }
$reference = Get-Content models/3w_fernandes_reference.json -Raw | ConvertFrom-Json
New-Item -ItemType Directory -Force $fernandesDir | Out-Null
if (-not (Test-Path $fernandesNotebook)) { Download (Raw-GitHub $reference.notebook) $fernandesNotebook }
if (-not (Test-Path $fernandesScores)) { Download (Raw-GitHub $reference.published_scores) $fernandesScores }

# ---------------------------------------------------------------- experiments
function OutputsPresent([string[]]$outputs) {
    foreach ($output in $outputs) {
        if (-not (Test-Path -LiteralPath $output -PathType Leaf) -or (Get-Item -LiteralPath $output).Length -eq 0) { return $false }
    }
    return $true
}

function Step([string]$name, [string[]]$done, [string]$python, [string[]]$arguments, [string]$path = $PythonPath, [switch]$Report, [switch]$Force) {
    if ($Resume -and -not $Force -and $done -and (OutputsPresent $done)) { Say "SKIP  $name"; return }
    Say "[$(Get-Date -Format 'HH:mm:ss')] START $name"
    $env:PYTHONPATH = $path; $env:PYTHONIOENCODING = 'utf-8'
    $previous = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    & $python @arguments 2>&1 | ForEach-Object { Say "$_" }
    $code = $LASTEXITCODE; $ErrorActionPreference = $previous
    Say "[$(Get-Date -Format 'HH:mm:ss')] END   $name (exit $code)"
    if ($code -ne 0 -and -not $Report) { throw "$name failed; see $log" }
    if ($done -and -not (OutputsPresent $done)) { throw "$name did not produce all expected files; see $log" }
}
Say '== experiments'
# 1. Vargas replay (Claim 1); it also times its decisions (Claim 12).
Step 'Vargas published replay (historical CPU)' @(
    'runs/3w-benchmark2-legacy/summary.json', 'runs/3w-benchmark2-legacy/predictions_by_window.csv', 'runs/3w-prediction-latency/vargas.csv'
) $Replay @('src/replays/replay_vargas.py', '--latency-output', 'runs/3w-prediction-latency/vargas.csv') '' -Force:$Retime
# 2. Neural comparison and ensemble, then the flagship (Claims 2, 5, 6, 8, 14, 15).
$ensembleModel = 'Four-model log-average ensemble'
$comparisonSummary = 'runs/3w-benchmark2-comparison-cuda/summary.json'
$comparisonCurrent = (Test-Path $comparisonSummary) -and (Select-String -Path $comparisonSummary -SimpleMatch $ensembleModel -Quiet)
Step 'project comparison (CUDA fit)' @(
    $comparisonSummary, 'runs/3w-benchmark2-comparison-cuda/predictions_by_window.csv', 'runs/3w-benchmark2-comparison-cuda/training.json'
) $Modern @('-m', 'src.scripts.models.compare_architectures', $real) -Force:(-not $comparisonCurrent)
Step 'flagship (CUDA fit)' @(
    'runs/3w-main-model-cuda/summary.json', 'runs/3w-main-model-cuda/predictions_by_window.csv'
) $Modern @('-m', 'src.scripts.models.run_flagship', $real)
$gpuSummary = 'runs/3w-cuda-training.json'
$gpuCurrent = (Test-Path $gpuSummary) -and (Select-String -Path $gpuSummary -SimpleMatch $ensembleModel -Quiet)
Step 'GPU training summary' $gpuSummary $Modern @('-m', 'src.scripts.reporting.summarize_cuda_training', '--output', $gpuSummary) -Force:(-not $gpuCurrent)
# 3. Fernandes replay against the 36 published scores (Claim 1), also timed (Claim 12).
Step 'Fernandes published replay (historical CPU)' @('runs/3w-fernandes/predictions.csv', 'runs/3w-prediction-latency/fernandes.csv') $Fernandes @(
    'src/replays/replay_fernandes.py', $real, '--notebook', $fernandesNotebook, '--scores', $fernandesScores, '--output', 'runs/3w-fernandes/predictions.csv', '--latency-output', 'runs/3w-prediction-latency/fernandes.csv'
) '' -Force:$Retime
# 4. Flagship development history: tuned on simulations, then scored on the real benchmark (Claim 9).
Step 'revision 0: calibrate' runs/3w-sensor-dynamics/calibration.json $Modern @('-m', 'src.scripts.studies.ridge_revisions', 'levels', 'calibrate', $sim)
Step 'revision 0: evaluate' runs/3w-sensor-dynamics/summary.json $Modern @('-m', 'src.scripts.studies.ridge_revisions', 'levels', 'evaluate', $real)
Step 'revision 1: calibrate' runs/3w-sensor-dynamics-multiscale/calibration.json $Modern @('-m', 'src.scripts.studies.ridge_revisions', 'levels', 'calibrate', $sim, '--multiscale', '--output', 'runs/3w-sensor-dynamics-multiscale')
Step 'revision 1: evaluate' runs/3w-sensor-dynamics-multiscale/summary.json $Modern @('-m', 'src.scripts.studies.ridge_revisions', 'levels', 'evaluate', $real, '--output', 'runs/3w-sensor-dynamics-multiscale')
Step 'revision 2: calibrate' runs/3w-sensor-change/calibration.json $Modern @('-m', 'src.scripts.studies.ridge_revisions', 'screen', 'calibrate', $sim)
Step 'revision 2: evaluate' runs/3w-sensor-change/summary.json $Modern @('-m', 'src.scripts.studies.ridge_revisions', 'screen', 'evaluate', $real)
$weightAudit = 'runs/3w-weight-audit/weight_audit.json'
$weightAuditCurrent = (
    (Test-Path -LiteralPath $weightAudit) -and
    (Select-String -LiteralPath $weightAudit -SimpleMatch '"flagship_sensitivity"' -Quiet)
)
Step 'score-weight audit' $weightAudit $Modern @('-m', 'src.scripts.studies.ridge_weight_selection', $sim) -Force:(-not $weightAuditCurrent)
Step 'screen grid: calibrate' runs/3w-main-validation/frozen.json $Modern @('-m', 'src.scripts.studies.flagship_screen_validation', 'calibrate', $sim)
Step 'screen grid: evaluate' runs/3w-main-validation/summary.json $Modern @('-m', 'src.scripts.studies.flagship_screen_validation', 'evaluate', $real)
# 5. Earlier revision on both cohorts and final ablation on real windows (Claims 9 and 13).
Step 'ablation reference' runs/3w-short-window-reference/predictions_by_window.csv $Modern @('-m', 'src.scripts.models.run_flagship', $real, '--config', 'models/3w_short_window_reference.json', '--output', 'runs/3w-short-window-reference')
Step 'ablation' runs/3w-flagship-ablation/summary.json $Modern @('-m', 'src.scripts.studies.flagship_ablation', $real, $sim)
Step 'final flagship ablation' runs/3w-flagship-ablation/final.json $Modern @('-m', 'src.scripts.studies.flagship_ablation', '--final', $real)
# 6. Claim 7: overlap-free cutoff tuning on simulations, frozen, then tested on real windows.
Step 'Claim 7: split check' runs/3w-claim-7/raw_split_check.json $Modern @('-m', 'src.validation.ensemble_overlap', 'split-check', $sim, $real, '--output', 'runs/3w-claim-7')
$claim7Policy = 'runs/3w-claim-7/validation_policy.json'
$claim7Summary = 'runs/3w-claim-7/test_summary.json'
$claim7Predictions = 'runs/3w-claim-7/test_predictions.csv'
$claim7Current = (Test-Path $claim7Policy) -and
    (Select-String -Path $claim7Policy -SimpleMatch $ensembleModel -Quiet) -and
    (Select-String -Path $claim7Policy -SimpleMatch 'highest_accuracy_then_fewest_false_alarms' -Quiet)
Step 'Claim 7: calibrate' @($claim7Policy, 'runs/3w-claim-7/validation_scores.csv') $Modern @('-m', 'src.validation.ensemble_overlap', 'calibrate', $sim, '--output', 'runs/3w-claim-7') -Force:(-not $claim7Current)
$policyHash = (Get-FileHash -LiteralPath $claim7Policy -Algorithm SHA256).Hash
$claim7TestCurrent = (OutputsPresent @($claim7Summary, $claim7Predictions)) -and
    (Select-String -Path $claim7Summary -SimpleMatch $policyHash -Quiet) -and
    ((Get-Content -LiteralPath $claim7Predictions -TotalCount 1) -match '(^|,)separated_transformer(,|$)')
Step 'Claim 7: evaluate' @($claim7Summary, $claim7Predictions) $Modern @('-m', 'src.validation.ensemble_overlap', 'evaluate', $real, '--output', 'runs/3w-claim-7') -Force:(-not $claim7TestCurrent)
# 7. Single-window latency with the selected ensemble cutoff (Claim 12).
$latencySummary = 'runs/3w-prediction-latency.json'
$latencyCurrent = (Test-Path $latencySummary) -and (Select-String -Path $latencySummary -SimpleMatch $policyHash -Quiet)
Step 'latency (CUDA fit, single-thread CPU prediction)' $latencySummary $Modern @(
    '-m', 'src.scripts.studies.prediction_latency', $real, '--output', $latencySummary
) -Force:($Retime -or -not $latencyCurrent)
# 8. Train/test overlap audit: published fit vs. overlap-removed fit (Claims 1 and 2).
Step 'overlap: Vargas' runs/3w-sampler-overlap/vargas.csv $Replay @('src/validation/audit_sampler_overlap.py', 'vargas', $vargasNotebook, $real, 'runs/3w-sampler-overlap/vargas.csv') ''
Step 'overlap: Fernandes' runs/3w-sampler-overlap/fernandes.csv $Fernandes @('src/validation/audit_sampler_overlap.py', 'fernandes', $fernandesNotebook, $real, 'runs/3w-sampler-overlap/fernandes.csv') ''
Step 'overlap: flagship and comparison' @(
    'runs/3w-sampler-overlap/flagship.csv', 'runs/3w-sampler-overlap/summary.json', 'runs/3w-sampler-overlap/predictions.csv'
) $Modern @('-m', 'src.validation.flagship_overlap', $real, 'runs/3w-main-model-cuda/predictions_by_window.csv')
# ---------------------------------------------------------------- results and explorer
Say '== results'
Step 'build explorer data' '' $Modern @('-m', 'src.scripts.reporting.build_demo', $real, '--output', 'runs/benchmark_data.js')
Step 'compare with committed results' '' $Modern @('-m', 'src.scripts.reporting.publish_results', '--check') -Report
Step 'refresh docs/ results' '' $Modern @('-m', 'src.scripts.reporting.publish_results')
Copy-Item -LiteralPath 'runs/benchmark_data.js' -Destination 'docs/explorer/benchmark_data.js'
Say "finished $(Get-Date)"
if (-not $NoOpen) { Start-Process (Resolve-Path docs/explorer/index.html).Path }
