# Full campaign on Windows PowerShell. Usage: .\scripts\run_all.ps1 [-Workers 4] [-Config configs\budget.yaml]
param([int]$Workers = 4, [string]$Config = "")
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
Remove-Item Env:ANTHROPIC_API_KEY -ErrorAction SilentlyContinue
$env:PYTHONIOENCODING = "utf-8"
$cfgArgs = @()
if ($Config -ne "") { $cfgArgs = @("--config", $Config) }
python -m pytest -q
if ($LASTEXITCODE -ne 0) { throw "tests failed" }
python check_llm.py --model haiku
if ($LASTEXITCODE -ne 0) { throw "Claude check failed (see RUN_GUIDE.md section 3)" }
foreach ($exp in @("main", "models", "ablation", "long")) {
    python run_experiments.py --experiment $exp --workers $Workers @cfgArgs
}
python evaluate.py @cfgArgs
