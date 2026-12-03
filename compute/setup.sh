#!/bin/bash
# Once per synced code dir <root>/<user>/<project>/code/<exp>/ on a FASRC login node: bash compute/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
P=$(cd ../.. && pwd)  # <root>/<user>/<project>
SCRATCH=/n/netscratch/ydu_lab/Lab/jfan425/cs2420-robot-cache-eviction  # = FASRC.scratch/<user>/<project>
mkdir -p "$SCRATCH/data"
[ -e "$P/data" ] || ln -s "$SCRATCH/data" "$P/data"  # shared RoboMME HDF5 files
uv sync --group robomme
