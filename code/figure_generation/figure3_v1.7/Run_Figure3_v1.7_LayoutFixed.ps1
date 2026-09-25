$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path

$candidates = @(
  "E:\R-4.5.3\bin\Rscript.exe",
  "E:\Rstudio\R-4.5.3\bin\Rscript.exe",
  "C:\Program Files\R\R-4.5.3\bin\Rscript.exe"
)

$Rscript = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $Rscript) {
  $cmd = Get-Command Rscript.exe -ErrorAction SilentlyContinue
  if ($cmd) { $Rscript = $cmd.Source }
}
if (-not $Rscript) { throw "Rscript.exe not found." }

Write-Host "Using: $Rscript"
& $Rscript (Join-Path $Here "Figure3_v1.7_UnitCorrected_LayoutFixed.R")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host ""
Write-Host "PASS - Figure 3 v1.7 layout-fixed outputs generated in:"
Write-Host (Join-Path $Here "output")
