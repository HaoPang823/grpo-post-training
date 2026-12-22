#!/bin/bash
# Rebuild nonthink_g4_30r_artifacts.zip from the uploaded .partNNN chunks.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out="$here/nonthink_g4_30r_artifacts.zip"
cat "$here"/nonthink_g4_30r_artifacts.zip.part* > "$out"
sha256sum "$out"
echo "Expected: AE1DFE89C5C7533D87AF6BEA89241EEB3B07D830B057A87814688CBCFF2BB5B4"
unzip -o "$out" -d "$here/.."
rm -f "$out"
