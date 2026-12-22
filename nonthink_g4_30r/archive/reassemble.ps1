# Rebuild nonthink_g4_30r_artifacts.zip from the uploaded .partNNN chunks.
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$out = Join-Path $here 'nonthink_g4_30r_artifacts.zip'
$parts = Get-ChildItem $here -Filter 'nonthink_g4_30r_artifacts.zip.part*' | Sort-Object Name
$fs = [IO.File]::Create($out)
try {
  foreach ($p in $parts) {
    $b = [IO.File]::ReadAllBytes($p.FullName)
    $fs.Write($b, 0, $b.Length)
  }
} finally { $fs.Dispose() }
(Get-FileHash $out -Algorithm SHA256).Hash
Write-Output 'Expected: AE1DFE89C5C7533D87AF6BEA89241EEB3B07D830B057A87814688CBCFF2BB5B4'
Expand-Archive -Path $out -DestinationPath (Split-Path -Parent $here) -Force
Remove-Item $out
