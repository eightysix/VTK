#!/bin/bash
#
# Benchmark the Metal volume-raycast harness and check for regressions.
#
# The cases mirror the post-cull matrix in volume_suite_handoff.md plus
# perf_investigation_part2.md (mv9 default, auto-dense, W1PRE, blue-noise
# jitter). The build tree must already exist and contain
# vtkMetalGLVisualComparison:
#
#   ./macos_metal_build.sh --resume --tests
#
# Usage:
#   ./run_macos_metal_bench.sh --save             # record build_macos_metal/bench_baseline.json
#   ./run_macos_metal_bench.sh --compare          # check current build against the baseline
#   ./run_macos_metal_bench.sh --compare --profile quick
#   ./run_macos_metal_bench.sh --profile full --save
#   ./run_macos_metal_bench.sh --compare --metal-only
#   ./run_macos_metal_bench.sh --build --compare
#   ./run_macos_metal_bench.sh --nifti /path/to/file.nii.gz --compare
#
# Profiles: quick (1024 only), standard (1024 + 2048, default), full
# (also 4096, oblique views, presets, SynthVolume). --tolerance defaults to
# 10%. The script rejects a binary older than MetalShaders.metal or the
# volume/poly data mappers; pass --allow-stale to override.
#
# Requires a GUI login session. See Rendering/Metal/Testing/metal_bench.py
# --help for all options.

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "${SCRIPT_DIR}/Rendering/Metal/Testing/metal_bench.py" "$@"
