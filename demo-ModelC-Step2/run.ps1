param([ValidateSet('IND','RC','Path')][string]$Topology='IND',[ValidateSet('preflight','fit','evaluate','check','report','all')][string]$Stage='all')
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$python=Join-Path $PSScriptRoot '..\demo\.venv\Scripts\python.exe'
function Invoke-ForwardStudy {
    & $python @args
    if ($LASTEXITCODE -ne 0) { throw "Failed $args" }
}
if ($Stage -in 'preflight','fit','all') {
    if (Test-Path "CTLE-$Topology\freeze.json") { throw 'Use a new sibling folder for fresh training, see README.md.' }
}
if ($Stage -in 'preflight','all') { Invoke-ForwardStudy data.py $Topology }
if ($Stage -in 'fit','all') {
    Invoke-ForwardStudy fit.py $Topology 0 1 2 3 4 5 6
    if ($Topology -eq 'Path') { Invoke-ForwardStudy fit.py $Topology 7 }
    Invoke-ForwardStudy refit.py $Topology
    Invoke-ForwardStudy evaluate.py $Topology select
}
if ($Stage -in 'evaluate','all') { Invoke-ForwardStudy evaluate.py $Topology test }
if ($Stage -in 'check','all') {
    Invoke-ForwardStudy checks.py $Topology
    Invoke-ForwardStudy diagnostics.py $Topology
}
if ($Stage -in 'report','all') { Invoke-ForwardStudy plots.py $Topology }
