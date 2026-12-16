<#
.SYNOPSIS
    Empacota e assina o plugin EscalaCut no formato oficial Adobe ZXP.
    Lê a versão automaticamente de CSXS/manifest.xml e gera EscalaCut_<versao>.zxp
    sem incluir scripts .bat/.ps1/.exe nem arquivos de teste dentro do pacote.
#>
param(
    [string]$OutputDir = "C:\Users\PC\.gemini\antigravity\scratch",
    [string]$ToolsDir = "C:\Users\PC\.gemini\antigravity\scratch\_zxp_tools",
    [string]$CertPassword = "EscalaCutCert2026"
)

$ErrorActionPreference = "Stop"

$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ManifestPath = Join-Path $ProjectDir "CSXS\manifest.xml"
if (-not (Test-Path $ManifestPath)) {
    throw "manifest.xml não encontrado em: $ManifestPath"
}

$manifestXml = Get-Content -Path $ManifestPath -Raw -Encoding UTF8
if ($manifestXml -notmatch 'ExtensionBundleVersion="([^"]+)"') {
    throw "ExtensionBundleVersion não encontrado em CSXS/manifest.xml"
}
$bundleVersion = $Matches[1]
$shortVersion = $bundleVersion -replace '\.0$', ''
$safeTag = $shortVersion -replace '\.', '_'

$zxpSignCmd = Join-Path $ToolsDir "ZXPSignCmd.exe"
if (-not (Test-Path $zxpSignCmd)) {
    throw "ZXPSignCmd.exe não encontrado em: $zxpSignCmd"
}

$stageDir = Join-Path $OutputDir ("_zxp_stage_" + $safeTag)
$zxpOut = Join-Path $OutputDir ("EscalaCut_" + $shortVersion + ".zxp")
$certPath = Join-Path $ToolsDir ("escalacut_" + $safeTag + "_cert.p12")

if (Test-Path $stageDir) { Remove-Item -Recurse -Force $stageDir }
if (Test-Path $zxpOut) { Remove-Item -Force $zxpOut }
if (Test-Path $certPath) { Remove-Item -Force $certPath }

New-Item -ItemType Directory -Path `
    (Join-Path $stageDir "CSXS"), `
    (Join-Path $stageDir "client"), `
    (Join-Path $stageDir "host"), `
    (Join-Path $stageDir "backend") -Force | Out-Null

Copy-Item (Join-Path $ProjectDir "CSXS\manifest.xml") (Join-Path $stageDir "CSXS\manifest.xml")
Copy-Item (Join-Path $ProjectDir "client\CSInterface.js") (Join-Path $stageDir "client\CSInterface.js")
Copy-Item (Join-Path $ProjectDir "client\index.html") (Join-Path $stageDir "client\index.html")
Copy-Item (Join-Path $ProjectDir "client\logo.png") (Join-Path $stageDir "client\logo.png")
Copy-Item (Join-Path $ProjectDir "client\main.js") (Join-Path $stageDir "client\main.js")
Copy-Item (Join-Path $ProjectDir "client\style.css") (Join-Path $stageDir "client\style.css")
Copy-Item (Join-Path $ProjectDir "client\updater.js") (Join-Path $stageDir "client\updater.js")
Copy-Item (Join-Path $ProjectDir "host\index.jsx") (Join-Path $stageDir "host\index.jsx")
Copy-Item (Join-Path $ProjectDir "backend\decupador_engine.py") (Join-Path $stageDir "backend\decupador_engine.py")
Copy-Item (Join-Path $ProjectDir "backend\requirements.txt") (Join-Path $stageDir "backend\requirements.txt")
Copy-Item (Join-Path $ProjectDir "README.md") (Join-Path $stageDir "README.md")

& $zxpSignCmd -selfSignedCert BR SP EscalaCut ("EscalaCut " + $shortVersion) $CertPassword $certPath
if ($LASTEXITCODE -ne 0) { throw "Falha ao gerar certificado autoassinado." }

& $zxpSignCmd -sign $stageDir $zxpOut $certPath $CertPassword
if ($LASTEXITCODE -ne 0) { throw "Falha ao assinar ZXP." }

& $zxpSignCmd -verify $zxpOut
if ($LASTEXITCODE -ne 0) { throw "Falha ao verificar assinatura do ZXP." }

Write-Host ""
Write-Host "Build concluído com sucesso: $zxpOut"
Get-Item $zxpOut | Select-Object Name, Length
Get-FileHash $zxpOut
