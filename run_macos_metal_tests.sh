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
# required. Missing ExternalData baselines/inputs for the selected suite are
# fetched automatically via Ninja before the tests run.
#
# Usage:
#   ./run_macos_metal_tests.sh                # core + volume + module suites
#   ./run_macos_metal_tests.sh --suite core   # RenderingCoreCxx-Metal (image compare + export)
#   ./run_macos_metal_tests.sh --suite volume # RenderingVolumeCxx-Metal (image compare + export)
#   ./run_macos_metal_tests.sh --suite module # VTK::RenderingMetal module tests
#   ./run_macos_metal_tests.sh --suite all    # default
#   ./run_macos_metal_tests.sh -j 4           # ctest parallelism
#   ./run_macos_metal_tests.sh --no-run       # analyze/export the last core/volume run
#   ./run_macos_metal_tests.sh --no-fetch     # skip automatic ExternalData fetch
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
NO_FETCH=0

show_usage() {
  awk 'NR > 1 { if (/^#/) { sub(/^# ?/, ""); print } else { exit } }' "${BASH_SOURCE[0]}"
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
    --no-fetch) NO_FETCH=1; shift ;;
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

fetch_test_data() {
  python3 - "$SCRIPT_DIR" "$BUILD_DIR" "$JOBS" "$@" <<'PY'
import glob
import os
import re
import subprocess
import sys

src, build, jobs = sys.argv[1], sys.argv[2], sys.argv[3]
suites = sys.argv[4:]
suite_dirs = {
    "core": "Rendering/Core",
    "volume": "Rendering/Volume",
    "module": "Rendering/Metal",
}

try:
    out = subprocess.check_output(
        ["ninja", "-C", build, "-t", "targets", "all"],
        text=True,
        stderr=subprocess.DEVNULL,
    )
except (OSError, subprocess.CalledProcessError) as exc:
    print(f"Warning: unable to query Ninja targets ({exc}); skipping test-data fetch.",
          file=sys.stderr)
    sys.exit(0)

known = {line.split(":", 1)[0] for line in out.splitlines() if ":" in line}
targets = set()


def add_source(rel):
    target = "ExternalData/" + rel
    if target in known:
        targets.add(target)


def add_testing(rel):
    full = os.path.join(src, "Testing", rel)
    if os.path.isfile(full + ".sha512"):
        add_source("Testing/" + rel)
        return
    for sha in glob.glob(full + ".*.sha512"):
        add_source("Testing/" + os.path.relpath(sha, os.path.join(src, "Testing"))[:-len(".sha512")])


def add_entry(tok):
    tok = tok.strip('"').strip("'")
    if not tok.startswith("Data/"):
        return
    if ",REGEX:" in tok:
        prefix = tok.split(",REGEX:", 1)[0]
    elif tok.endswith("/"):
        prefix = tok
    else:
        add_testing(tok)
        return
    base = os.path.join(src, "Testing", prefix)
    pattern = base + ("**/*.sha512" if prefix.endswith("/") else ".*.sha512")
    for sha in glob.glob(pattern, recursive=True):
        add_source("Testing/" + os.path.relpath(sha, os.path.join(src, "Testing"))[:-len(".sha512")])


cache_path = os.path.join(build, "CMakeCache.txt")
cache = open(cache_path, errors="ignore").read() if os.path.exists(cache_path) else ""
python_on = bool(re.search(r"^VTK_WRAP_PYTHON:BOOL=ON$", cache, re.M))

for suite in suites:
    root = os.path.join(src, suite_dirs[suite], "Testing")
    for cmake in sorted(glob.glob(os.path.join(root, "**", "CMakeLists.txt"), recursive=True)):
        text = open(cmake, errors="ignore").read()
        if not python_on:
            text = re.sub(
                r"\bif\s*\(\s*VTK_WRAP_PYTHON\s*\).*?\bendif\s*\(\s*\)",
                "",
                text,
                flags=re.S | re.I,
            )
        for block in re.findall(r"vtk_module_test_data\s*\((.*?)\)", text, re.S):
            for tok in block.split():
                add_entry(tok)
    for source in sorted(glob.glob(os.path.join(root, "**", "*.cxx"), recursive=True)):
        text = open(source, errors="ignore").read()
        for match in re.finditer(r'"((?:Data/)[^"\n]+)"', text):
            add_entry(match.group(1))
    for sha in glob.glob(os.path.join(root, "Data", "Baseline", "*.sha512")):
        add_source(os.path.relpath(sha, src)[:-len(".sha512")])


def missing(paths):
    return sorted(t for t in paths if not os.path.exists(os.path.join(build, t)))


def fetch(paths):
    if not paths:
        return
    print(f"== Fetching {len(paths)} missing test data file(s)...")
    proc = subprocess.run(
        ["ninja", "-C", build, "-j", str(jobs), *paths],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if proc.returncode != 0:
        sys.stdout.write(proc.stdout)
        sys.stderr.write("Error: failed to fetch missing test data.\n")
        sys.exit(proc.returncode)


fetch(missing(targets))

sidecars = set()
for target in list(targets):
    if not target.endswith((".mhd", ".nhdr")):
        continue
    path = os.path.join(build, target)
    if not os.path.exists(path):
        continue
    text = open(path, errors="ignore").read()
    for match in re.finditer(r"^\s*ElementDataFile\s*=\s*(\S+)\s*$", text, re.M):
        name = match.group(1).strip('"').strip("'")
        if name.upper() == "LIST" or os.path.isabs(name):
            continue
        if not target.startswith("ExternalData/Testing/"):
            continue
        rel = os.path.dirname(target[len("ExternalData/Testing/"):])
        side_rel = os.path.normpath(os.path.join("Testing", rel, name))
        if os.path.isfile(os.path.join(src, side_rel + ".sha512")):
            side_target = "ExternalData/" + side_rel
            if side_target in known and side_target not in targets:
                sidecars.add(side_target)
targets |= sidecars
fetch(missing(targets))
PY
}

if [ "${NO_RUN}" -eq 0 ] && [ "${NO_FETCH}" -eq 0 ]; then
  if [ "${SUITE}" = "all" ]; then
    fetch_test_data core volume module
  else
    fetch_test_data "${SUITE}"
  fi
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
