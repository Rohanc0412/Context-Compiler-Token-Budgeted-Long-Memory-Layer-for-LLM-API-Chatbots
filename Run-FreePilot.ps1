# Run from Windows PowerShell or PowerShell 7. The optional prompt masks the key.
$ErrorActionPreference = "Stop"
Push-Location -LiteralPath $PSScriptRoot
$temporaryKey = $false
try {
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        throw "Install uv or run python -m scripts.live_pilot from the project environment."
    }
    $keyInFile = (Test-Path -LiteralPath ".env") -and (Select-String -Quiet -LiteralPath ".env" -Pattern '^OPENROUTER_API_KEY=.+')
    if (-not $env:OPENROUTER_API_KEY -and -not $keyInFile) {
        $secret = Read-Host "OpenRouter API key for up to 48 synthetic Gemma requests" -AsSecureString
        $credential = [System.Management.Automation.PSCredential]::new("local", $secret)
        $env:OPENROUTER_API_KEY = $credential.GetNetworkCredential().Password
        $temporaryKey = $true
    }
    uv run --no-project --python 3.12 --with httpx==0.26.0 --with python-dotenv==1.0.1 -m scripts.live_pilot
    if ($LASTEXITCODE -ne 0) { throw "Pilot incomplete. Rerun to resume saved responses." }
}
finally {
    if ($temporaryKey) { Remove-Item Env:OPENROUTER_API_KEY -ErrorAction SilentlyContinue }
    Pop-Location
}
