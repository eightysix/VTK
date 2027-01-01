#!/bin/bash
#
# Benchmark the Metal/GL rendering harness and check for regressions.
#
# The default standard profile includes the post-cull volume-raycast matrix
# from volume_suite_handoff.md and perf_investigation_part2.md (mv9 default,
# auto-dense, W1PRE, blue-noise jitter) plus poly-data mapper complexity and
# draw-call scenes. The build tree must already exist and contain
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
# Profiles: quick (1024 volume subset), standard (1024 + 2048 volume plus
# poly-data mapper scenes, default), full (also 4096, oblique views, presets,
# SynthVolume). --tolerance defaults to
# 10%. The script rejects a binary older than MetalShaders.metal or the
# volume/poly data mappers; pass --allow-stale to override.
#
# Requires a GUI login session. See Rendering/Metal/Testing/metal_bench.py
# --help for all options.

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "${SCRIPT_DIR}/Rendering/Metal/Testing/metal_bench.py" "$@"
