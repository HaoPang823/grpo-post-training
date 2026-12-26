# Reassemble the gzipped benchmark log from its 64KB parts.
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$parts = Get-ChildItem 'bench30b_gpu_eagle3_e3b_2048.log.gz.part*' | Sort-Object Name
$out = New-Object System.IO.MemoryStream
foreach ($p in $parts) {
  $b = [IO.File]::ReadAllBytes($p.FullName)
  $out.Write($b, 0, $b.Length)
}
[IO.File]::WriteAllBytes((Join-Path $PSScriptRoot 'bench30b_gpu_eagle3_e3b_2048.log.gz'), $out.ToArray())
Write-Output "OK: bench30b_gpu_eagle3_e3b_2048.log.gz ($($out.Length) B)"
