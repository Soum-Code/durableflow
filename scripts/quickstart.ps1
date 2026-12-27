# Installs DurableFlow into .venv, runs the example, then runs the regression gate.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)

function Invoke-Step([string]$Name, [scriptblock]$Command) {
    Write-Host "`n== $Name"
    & $Command
    if ($LASTEXITCODE -ne 0) { throw "$Name failed with exit code $LASTEXITCODE" }
}

$python = '.\.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    Invoke-Step 'Check Python 3.11+' {
        python -c 'import sys; sys.exit(sys.version_info < (3, 11))'
    }
    Invoke-Step 'Create .venv' { python -m venv .venv }
}
Invoke-Step 'Install' { & $python -m pip install --quiet --disable-pip-version-check -e '.[dev]' }
Invoke-Step 'Run and fork the example agent' { & $python examples\support_agent.py }
Invoke-Step 'Regression gate' {
    & $python -m durableflow.cli regress `
        --agent examples.support_agent:AGENT `
        --config examples.support_agent:CONFIG `
        --model examples.support_agent:policy_model `
        --golden regression\golden
}
Write-Host "`nDurableFlow is working."
