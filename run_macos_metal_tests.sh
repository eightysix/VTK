#!/bin/bash
#
# Run the Metal test suites against the macOS test build.
#
# The build tree must already exist and have been configured with tests, i.e.
# produced by:
#
#   ./macos_metal_build.sh --resume --tests
#
# The test binaries are NOT built here; rebuild first if Metal sources or the
# tests changed. Tests render to the WindowServer, so a GUI login session is
# required.
#
# Usage:
#   ./run_macos_metal_tests.sh                # core + volume + module suites
#   ./run_macos_metal_tests.sh --suite core   # RenderingCoreCxx-Metal (image compare + export)
#   ./run_macos_metal_tests.sh --suite volume # RenderingVolumeCxx-Metal (image compare + export)
#   ./run_macos_metal_tests.sh --suite module # VTK::RenderingMetal module tests
#   ./run_macos_metal_tests.sh --suite all    # default
#   ./run_macos_metal_tests.sh -j 4           # ctest parallelism
#   ./run_macos_metal_tests.sh --no-run       # analyze/export the last core/volume run
#
# The core/volume suites are driven by Rendering/Metal/Testing/metal_ctest_report.py
# (pass/fail/crash report, per-test ImageError buckets, and a review folder with
# Metal/baseline/diff PNGs). The module suite runs through plain ctest.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build_macos_metal"
REPORT_SCRIPT="${SCRIPT_DIR}/Rendering/Metal/Testing/metal_ctest_report.py"
SUITE="all"
JOBS="$(sysctl -n hw.ncpu)"
NO_RUN=0

show_usage() {
  sed -n '2,29p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  exit 1
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --suite) [ -n "$2" ] || show_usage; SUITE="$2"; shift 2 ;;
    --suite=*) SUITE="${1#*=}"; shift ;;
    -b|--build-dir) [ -n "$2" ] || show_usage; BUILD_DIR="$2"; shift 2 ;;
    --build-dir=*) BUILD_DIR="${1#*=}"; shift ;;
    -j|--jobs) [ -n "$2" ] || show_usage; JOBS="$2"; shift 2 ;;
    --jobs=*) JOBS="${1#*=}"; shift ;;
    -n|--no-run) NO_RUN=1; shift ;;
    -h|--help) show_usage ;;
    *) echo "Unknown option: $1" >&2; show_usage ;;
  esac
done

case "$SUITE" in
  core|volume|module|all) ;;
  *) echo "Unknown suite: $SUITE (use core, volume, module, or all)" >&2; exit 1 ;;
esac

BUILD_DIR="$(cd "${BUILD_DIR}" 2>/dev/null && pwd)" || {
  echo "Error: build dir not found: ${BUILD_DIR}" >&2
  echo "Run ./macos_metal_build.sh --resume --tests first." >&2
  exit 1
}

if [ ! -f "${BUILD_DIR}/CMakeCache.txt" ]; then
  echo "Error: ${BUILD_DIR} is not a configured build tree." >&2
  exit 1
fi

if ! grep -qE '^VTK_BUILD_TESTING:STRING=(ON|WANT)$' "${BUILD_DIR}/CMakeCache.txt"; then
  echo "Error: tests are not enabled in ${BUILD_DIR}." >&2
  echo "Reconfigure with: ./macos_metal_build.sh --resume --tests" >&2
  exit 1
fi

run_report() {
  local prefix="$1"
  if [ "${NO_RUN}" -eq 1 ]; then
    python3 "${REPORT_SCRIPT}" -p "${prefix}" -b "${BUILD_DIR}" -j "${JOBS}" --no-run
  else
    python3 "${REPORT_SCRIPT}" -p "${prefix}" -b "${BUILD_DIR}" -j "${JOBS}"
  fi
}

run_module() {
  echo "== ctest --test-dir ${BUILD_DIR} -R RenderingMetal -j ${JOBS}"
  ctest --test-dir "${BUILD_DIR}" -R "RenderingMetal" -j "${JOBS}" \
        --output-on-failure
}

case "$SUITE" in
  core)   run_report RenderingCoreCxx-Metal ;;
  volume) run_report RenderingVolumeCxx-Metal ;;
  module) run_module ;;
  all)
    run_report RenderingCoreCxx-Metal
    run_report RenderingVolumeCxx-Metal
    run_module
    ;;
esac
