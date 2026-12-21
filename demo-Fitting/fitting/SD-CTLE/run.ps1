param([ValidateSet("preflight","fit","evaluate","reload","verify","report","all")][string]$Stage="verify")
$ErrorActionPreference="Stop"
Set-Location $PSScriptRoot
$python=Join-Path $PSScriptRoot "..\demo\.venv\Scripts\python.exe"
$env:PYTHONUTF8="1"
$env:OPENBLAS_NUM_THREADS="1"
function Invoke-ModelCStudy {
    & $python @args
    if ($LASTEXITCODE -ne 0) { throw "Study failed $args" }
}
if ($Stage -in "preflight","all") {
    if (Test-Path freeze.json) { throw "Use a new sibling directory for refitting. See report.md" }
    Invoke-ModelCStudy data.py
    Invoke-ModelCStudy diagnose.py
}
if ($Stage -in "fit","all") {
    if (Test-Path freeze.json) { throw "Use a new sibling directory for refitting. See report.md" }
    Invoke-ModelCStudy fit.py C0 C1 C2 C3 C4 C5 C6 C7 C8
    Invoke-ModelCStudy refit.py
    Invoke-ModelCStudy evaluate.py select
}
if ($Stage -in "evaluate","all") { Invoke-ModelCStudy evaluate.py test }
if ($Stage -in "reload","all") {
    Invoke-ModelCStudy forward.py
    Invoke-ModelCStudy checks.py
    Invoke-ModelCStudy supplement.py
}
if ($Stage -in "verify","all") {
    Invoke-ModelCStudy pack.py arrays
    Invoke-ModelCStudy verify.py
}
if ($Stage -in "report","all") {
    Invoke-ModelCStudy plots.py
    Invoke-ModelCStudy report.py
    Invoke-ModelCStudy pack.py zip
}
