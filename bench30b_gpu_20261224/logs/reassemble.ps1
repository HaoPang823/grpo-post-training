# Reassemble all gzip+split full logs in this directory.
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$found = $false
Get-ChildItem -Path $dir -Filter '*.log.gz.part001' | Sort-Object Name | ForEach-Object {
  $base = $_.FullName -replace '\.part001$',''
  $out = $base -replace '\.gz$',''
  $parts = Get-ChildItem -Path $dir -Filter ((Split-Path $base -Leaf) + '.part*') | Sort-Object Name
  $ms = New-Object IO.MemoryStream
  foreach ($p in $parts) { $b = [IO.File]::ReadAllBytes($p.FullName); $ms.Write($b,0,$b.Length) }
  $ms.Position = 0
  $gz = New-Object IO.Compression.GzipStream($ms,[IO.Compression.CompressionMode]::Decompress)
  $fs = [IO.File]::Create($out); $gz.CopyTo($fs); $fs.Close(); $gz.Close()
  Write-Output ("wrote {0} ({1} bytes)" -f $out,(Get-Item $out).Length)
  $found = $true
}
if (-not $found) { throw "no *.log.gz.part001 found in $dir" }