# perf_cross_20261230

Cross experiment: separate log-prob forward (legacy) vs in-train feature collection (current).
See `summary.md`.

Logs are gzip-compressed and split into 40000-byte parts. Reassemble with:

    cat legacy.log.gz.part* > legacy.log.gz && gunzip legacy.log.gz

On PowerShell, concatenate the parts in name order with [IO.File]::OpenRead/CopyTo, then gunzip.
