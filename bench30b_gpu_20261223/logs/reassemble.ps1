param([Parameter(Mandatory=$true)][ValidateSet('baseline','dspark')][string]$case)
$base = switch ($case) {
  'baseline' { 'bench30b_gpu_baseline.log.gz' }
  'dspark'   { 'bench30b_gpu_dspark.log.gz' }
}
$out = $base -replace '\.gz$',''
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$parts = Get-ChildItem -Path $dir -Filter "$base.part*" | Sort-Object Name
if (-not $parts) { throw "no parts found for $base in $dir" }
$ms = New-Object IO.MemoryStream
foreach ($p in $parts) { $b = [IO.File]::ReadAllBytes($p.FullName); $ms.Write($b,0,$b.Length) }
$ms.Position = 0
$gz = New-Object IO.Compression.GzipStream($ms,[IO.Compression.CompressionMode]::Decompress)
$outPath = Join-Path $dir $out
$fs = [IO.File]::Create($outPath)
$gz.CopyTo($fs); $fs.Close(); $gz.Close()
Write-Output ("wrote {0} ({1} bytes)" -f $outPath,(Get-Item $outPath).Length)
