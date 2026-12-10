#!/bin/bash
# Scaling benchmark: dekadal SPI with a 3-dekad accumulation, ERA5 1991-2025, 0-70E 34-72N, reference 1991-2020, 1-16 processes
# Run from the repository root after 'pip install -e .'; XND_DATA must point to the input files
for n in 1 2 4 8 16; do
  systemd-run --user --scope -q -p MemoryMax=30G -p MemorySwapMax=0 -E XND_DATA=$XND_DATA \
    python benchmarks/unit.py $n 0,70,34,72 2>&1 | grep -E '^ncores=|Error|Killed'
done
