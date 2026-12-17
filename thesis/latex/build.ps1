param([switch]$DeCuong)
$ErrorActionPreference = 'Stop'
$taskRoot = [System.IO.Path]::GetFullPath($PSScriptRoot)
$taskBuild = Join-Path $taskRoot 'build'
New-Item -ItemType Directory -Path $taskBuild -Force | Out-Null
$taskEntry = if ($DeCuong) { 'de-cuong' } else { 'main' }
Push-Location $taskRoot
try {
    & xelatex -interaction=nonstopmode -halt-on-error -file-line-error -output-directory=build "$taskEntry.tex" *> (Join-Path $taskBuild "$taskEntry-pass1.txt")
    if ($LASTEXITCODE -ne 0) { throw "XeLaTeX pass 1 failed: build/$taskEntry-pass1.txt" }
    & bibtex "build/$taskEntry" *> (Join-Path $taskBuild "$taskEntry-bibtex.txt")
    if ($LASTEXITCODE -ne 0) { throw "BibTeX failed: build/$taskEntry-bibtex.txt" }
    foreach ($taskPass in 2,3,4) {
        & xelatex -interaction=nonstopmode -halt-on-error -file-line-error -output-directory=build "$taskEntry.tex" *> (Join-Path $taskBuild "$taskEntry-pass$taskPass.txt")
        if ($LASTEXITCODE -ne 0) { throw "XeLaTeX pass $taskPass failed: build/$taskEntry-pass$taskPass.txt" }
        if ($taskPass -eq 2) {
            # Captions in the list of figures can add earlier citation occurrences.
            & bibtex "build/$taskEntry" *> (Join-Path $taskBuild "$taskEntry-bibtex-final.txt")
            if ($LASTEXITCODE -ne 0) { throw "Final BibTeX pass failed: build/$taskEntry-bibtex-final.txt" }
        }
    }
    $taskLog = Get-Content -LiteralPath (Join-Path $taskBuild "$taskEntry.log") -Raw
    if ($taskLog -match 'LaTeX Warning: (Citation|Reference).*undefined|There were undefined references|Missing character:|Overfull \\[hv]box|ignored error:|LaTeX Error:') {
        throw "Unresolved references, missing glyphs or overfull layout: build/$taskEntry.log"
    }
    Copy-Item -LiteralPath (Join-Path $taskBuild "$taskEntry.pdf") -Destination (Join-Path $taskRoot "$taskEntry.pdf") -Force
    Write-Output "Built $taskRoot/$taskEntry.pdf"
} finally { Pop-Location }
