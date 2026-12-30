# Reassemble split gzip logs. Run from this directory.
$ErrorActionPreference = 'Stop'
foreach ($f in '4b_dspark_2r','4b_eagle3_2r','30b_dspark_2r','30b_eagle3_2r') {
  $parts = Get-ChildItem "$f.log.gz.part*" | Sort-Object Name
  $out = [IO.File]::Create("$f.log.gz")
  foreach ($p in $parts) {
    $b = [IO.File]::ReadAllBytes($p.FullName)
    $out.Write($b, 0, $b.Length)
  }
  $out.Dispose()
  $in = [IO.File]::OpenRead("$f.log.gz")
  $gz = [IO.Compression.GZipStream]::new($in, [IO.Compression.CompressionMode]::Decompress)
  $dst = [IO.File]::Create("$f.log")
  $gz.CopyTo($dst); $dst.Dispose(); $gz.Dispose(); $in.Dispose()
  Remove-Item "$f.log.gz"
  Write-Output "restored $f.log"
}
