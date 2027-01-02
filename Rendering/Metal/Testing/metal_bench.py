#!/usr/bin/env python3
"""Benchmark the Metal/GL rendering harness and gate against a baseline.

The default `standard` profile includes the volume-raycast matrix below plus
poly-data mapper scenes: the `CpxGeom*`/`CpxPoint*`/`CpxCell*`/`CpxActor*`
complexity scenes, the composite/glyph/2D/texture mapper scenes, and the
reslice MPR scenes (`vtkImageResliceMapper`, Metal GPU vs GL CPU, covering
MIP/mean/MinIP slabs and oblique/axial/coronal/sagittal orientations). The `quick`
profile remains the 1024 volume subset.

The volume cases mirror the latest canonical measurements: the Sep 5 2026
post-cull follow-up in Rendering/Metal/PerformanceInvestigation/volume_suite_handoff.md
(plus perf_investigation_part2.md sections 28-34/41): mv9 default, auto-dense,
W1PRE default, blue-noise tile jitter, NIFTI identity, DICOM with and without
forced Y transpose.

Important: the fine-NIFTI numbers in perf_investigation_part2.md sections
13.3/16/33 predate the parity-driven removal of the 0.02 shading cull
(volume_suite_handoff.md, "cull-removal fallout"). They are ~2x faster than
the current tree by design; the `doc` column below uses the post-cull
handoff numbers where available.

The docs' own errata also correct the DICOM SD0.5 rows: the old 14 ms values
were SD4 duplicates; real Airways blocks-on fine is ~36-40 ms at 1024 and
~96 ms at 2048 (§26.4/§26.6). Those refs are used below.

Poly-data cases mirror the complexity-scaling and mapper scenes in
TestMetalGLVisualComparison (`--bench --complexity`) and
MetalGLNearParityAnalysis.md. Their doc_ms/doc_ratio references are the
Jan 2027 reps-7 baseline; the older doc numbers predate the current tree.

The harness is the existing vtkMetalGLVisualComparison --bench mode: each
case renders a scene with GL and Metal, synchronizes inside the timed region,
and reports mean ms/frame plus the Metal/GL ratio. A baseline JSON records the
same cases; --compare fails when both Metal ms and M/GL regress beyond the
tolerance. The `doc` column is informational, using the post-cull handoff /
corrected `perf_investigation_part2.md` refs, not a gate (thermal/commit
drift is expected).

Typical use:

    # record a baseline on the current build
    ./run_macos_metal_bench.sh --save

    # after changing shader code, rebuild, then check for major regressions
    ./run_macos_metal_bench.sh --compare

    # quick iteration subset
    ./run_macos_metal_bench.sh --compare --profile quick

The script does not build. Rebuild with:

    cmake --build build_macos_metal --target vtkMetalGLVisualComparison -j$(sysctl -n hw.ncpu)

or ./macos_metal_build.sh --resume --tests. Use --build to run the target build
automatically; a stale binary is rejected unless --allow-stale is passed.

Requires a GUI login session (the harness renders to the WindowServer) and
python3 (stdlib only).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[3]
BIN_NAME = "vtkMetalGLVisualComparison"
DEFAULT_BUILD_DIR = REPO / "build_macos_metal"
DEFAULT_BASELINE = DEFAULT_BUILD_DIR / "bench_baseline.json"
DICOM_DEFAULT = Path("/Users/macair/Public/IMR/CTIMR/IMRToraceAddome")
NIFTI_DEFAULTS = [
    Path("/Users/macair/Public/IMR/7T-MRI/Synthesized_FLASH25_downsampled_200um.nii.gz"),
    Path("/Users/macair/Public/IMR/7T-MRI/Synthesized_FLASH25_downsampled_200um.nii"),
]
SOURCE_FILES = [
    REPO / "Rendering/Metal/Shaders/MetalShaders.metal",
    REPO / "Rendering/Metal/vtkMetalGPUVolumeRayCastMapper.mm",
    REPO / "Rendering/Metal/vtkMetalPolyDataMapper.mm",
    REPO / "Rendering/Metal/vtkMetalImageResliceMapper.mm",
    REPO / "Rendering/Metal/Testing/Cxx/TestMetalScenes.h",
    REPO / "Rendering/Metal/Testing/Cxx/TestMetalGLVisualComparison.cxx",
    REPO / "Rendering/Metal/BlueNoise64.h",
]

# Latest-doc invariants: blue-noise tile jitter, mv9, min/max acceleration.
# Dense/W1PRE/blocks are defaults on the current tree; do not force them so the
# case exercises the shipping path.
BASE_ENV = {
    "MTL_DEBUG_LAYER": "0",
    "VTK_METAL_TEST_IMAGE_SAMPLE_DISTANCE": "1.0",
    "VTK_METAL_TEST_NUM_SLABS": "1",
    "VTK_METAL_TEST_IGN_JITTER": "0",
    "VTK_METAL_TEST_JITTER": "1",
    "VTK_METAL_TEST_MARCH_VARIANT": "9",
    "VTK_METAL_TEST_MINMAX": "1",
    "VTK_METAL_TEST_ACCEL": "1",
}


@dataclass(frozen=True)
class Case:
    name: str
    scene: str
    sd: str
    size: int
    env: tuple[tuple[str, str], ...] = ()
    requires: Optional[str] = None
    doc_ms: Optional[float] = None
    doc_ratio: Optional[float] = None
    note: str = ""
    height: Optional[int] = None
    complexity: bool = False
    flags: tuple[str, ...] = ()

    def env_dict(self) -> dict[str, str]:
        return dict(self.env)


def _case(
    name: str,
    scene: str,
    sd: str,
    size: int,
    env: Optional[dict[str, str]] = None,
    requires: Optional[str] = None,
    doc_ms: Optional[float] = None,
    doc_ratio: Optional[float] = None,
    note: str = "",
    height: Optional[int] = None,
    complexity: bool = False,
    flags: tuple[str, ...] = (),
) -> Case:
    return Case(
        name=name,
        scene=scene,
        sd=sd,
        size=size,
        env=tuple(sorted((env or {}).items())),
        requires=requires,
        doc_ms=doc_ms,
        doc_ratio=doc_ratio,
        note=note,
        height=height,
        complexity=complexity,
        flags=tuple(flags),
    )


def _cases_quick() -> list[Case]:
    return [
        _case("nifti-1024-sd4", "NIFTIVolume", "4", 1024, requires="nifti",
              doc_ms=8.0, doc_ratio=0.80, note="post-cull (094 ref 8.9)"),
        _case("nifti-1024-sd05", "NIFTIVolume", "0.5", 1024, requires="nifti",
              doc_ms=16.40, doc_ratio=0.90, note="handoff Sep5 (post-cull)"),
        _case("dicom-y-1024-sd4", "DICOMVolume", "4", 1024,
              env={"VTK_METAL_TEST_VOLTRANSPOSE_AXIS": "y"}, requires="dicom",
              doc_ms=6.1, doc_ratio=0.14, note="post-cull (094 ref 6.1)"),
        _case("dicom-y-1024-sd05", "DICOMVolume", "0.5", 1024,
              env={"VTK_METAL_TEST_VOLTRANSPOSE_AXIS": "y"}, requires="dicom",
              doc_ms=14.3, note="post-cull (094 ref 14.2; 39.8 was a mislabeled row)"),
        _case("vrc-1024-sd4", "VolumeRayCast", "4", 1024,
              doc_ratio=0.45, note="S34; fixed-cost, ratio noisy"),
        _case("vrc-1024-sd05", "VolumeRayCast", "0.5", 1024,
              doc_ratio=0.93, note="S34; fixed-cost, ratio noisy"),
    ]


def _poly_cases() -> list[Case]:
    cpx = [
        ("polydata-geom-lo", "CpxGeomLo", "4x4 sphere grid, lean opaque",
         0.40, 0.800),
        ("polydata-geom-hi", "CpxGeomHi", "10x10 sphere grid, lean opaque",
         1.69, 0.889),
        ("polydata-geom-big", "CpxGeomBig", "16x16 sphere grid, lean opaque",
         2.65, 1.015),
        ("polydata-point-lo", "CpxPointLo", "4x4 sphere grid, per-point scalars",
         0.42, 0.824),
        ("polydata-point-hi", "CpxPointHi", "10x10 sphere grid, per-point scalars",
         1.74, 0.902),
        ("polydata-point-big", "CpxPointBig", "16x16 sphere grid, per-point scalars",
         2.66, 0.896),
        ("polydata-cell-lo", "CpxCellLo",
         "4x4 sphere grid, per-cell scalars (CellColor scene)", 0.41, 0.759),
        ("polydata-cell-hi", "CpxCellHi", "10x10 sphere grid, per-cell scalars",
         1.86, 0.989),
        ("polydata-cell-big", "CpxCellBig", "16x16 sphere grid, per-cell scalars",
         2.75, 0.989),
        ("polydata-actor-lo", "CpxActorLo", "8x8 actor grid, draw-call bound",
         0.60, 0.759),
        ("polydata-actor-hi", "CpxActorHi", "32x32 actor grid, draw-call bound",
         6.73, 0.754),
    ]
    out = [
        _case(name, scene, "-", 800, complexity=True,
              doc_ms=doc_ms, doc_ratio=doc_ratio, note=note)
        for name, scene, note, doc_ms, doc_ratio in cpx
    ]
    out += [
        _case("polydata-composite", "CompositePolyDataMapper", "-", 600,
              height=300, doc_ms=0.26, doc_ratio=0.722,
              note="composite poly-data mapper"),
        _case("polydata-glyph3d", "Glyph3DMapper", "-", 600,
              height=300, doc_ms=0.33, doc_ratio=0.971,
              note="glyph 3D mapper"),
        _case("polydata-2d", "PolyDataMapper2D", "-", 600,
              height=300, doc_ms=0.28, doc_ratio=0.800,
              note="2D overlay poly-data mapper"),
        _case("polydata-texture", "Texture", "-", 600,
              height=300, doc_ms=0.25, doc_ratio=0.694,
              note="textured poly-data mapper"),
    ]
    return out


def _reslice_cases() -> list[Case]:
    return [
        _case("reslice-1024-float", "ResliceMPR1024", "-", 1024,
              env={"VTK_METAL_TEST_RESLICE_TYPE": "float"},
              flags=("--reslice",), doc_ms=0.99, doc_ratio=0.032,
              note="MPR 10 mm MIP, 256x256x160 float"),
        _case("reslice-1024-uint16", "ResliceMPR1024", "-", 1024,
              env={"VTK_METAL_TEST_RESLICE_TYPE": "uint16"},
              flags=("--reslice",), doc_ms=1.09, doc_ratio=0.035,
              note="MPR 10 mm MIP, 256x256x160 uint16"),
        _case("reslice-1024-uint8", "ResliceMPR1024", "-", 1024,
              env={"VTK_METAL_TEST_RESLICE_TYPE": "uint8"},
              flags=("--reslice",), doc_ms=0.98, doc_ratio=0.030,
              note="MPR 10 mm MIP, 256x256x160 uint8"),
        _case("reslice-2048-float", "ResliceMPR2048", "-", 2048, height=1536,
              env={"VTK_METAL_TEST_RESLICE_TYPE": "float"},
              flags=("--reslice",), doc_ms=1.97, doc_ratio=0.032,
              note="MPR 10 mm MIP, 512x512x160 float"),
        _case("reslice-2048-uint16", "ResliceMPR2048", "-", 2048, height=1536,
              env={"VTK_METAL_TEST_RESLICE_TYPE": "uint16"},
              flags=("--reslice",), doc_ms=1.91, doc_ratio=0.031,
              note="MPR 10 mm MIP, 512x512x160 uint16"),
        # Slab modes and camera-facing orientations: same volume geometry,
        # varying the per-sample work (mean/min) and the 3D texture access
        # pattern along the patient axes.
        _case("reslice-1024-float-mean", "ResliceMPR1024", "-", 1024,
              env={"VTK_METAL_TEST_RESLICE_TYPE": "float",
                   "VTK_METAL_TEST_RESLICE_SLAB": "mean"},
              flags=("--reslice",), doc_ms=1.12, doc_ratio=0.036,
              note="MPR 10 mm mean, oblique"),
        _case("reslice-1024-float-mean-20mm", "ResliceMPR1024", "-", 1024,
              env={"VTK_METAL_TEST_RESLICE_TYPE": "float",
                   "VTK_METAL_TEST_RESLICE_SLAB": "mean",
                   "VTK_METAL_TEST_RESLICE_THICKNESS": "20"},
              flags=("--reslice",), doc_ms=1.43, doc_ratio=0.027,
              note="MPR 20 mm mean, oblique"),
        _case("reslice-1024-float-min", "ResliceMPR1024", "-", 1024,
              env={"VTK_METAL_TEST_RESLICE_TYPE": "float",
                   "VTK_METAL_TEST_RESLICE_SLAB": "min"},
              flags=("--reslice",), doc_ms=1.04, doc_ratio=0.033,
              note="MPR 10 mm MinIP, oblique"),
        _case("reslice-1024-uint16-mean", "ResliceMPR1024", "-", 1024,
              env={"VTK_METAL_TEST_RESLICE_TYPE": "uint16",
                   "VTK_METAL_TEST_RESLICE_SLAB": "mean"},
              flags=("--reslice",), doc_ms=1.04, doc_ratio=0.034,
              note="MPR 10 mm mean, 256x256x160 uint16"),
        _case("reslice-1024-float-axial", "ResliceMPR1024", "-", 1024,
              env={"VTK_METAL_TEST_RESLICE_TYPE": "float",
                   "VTK_METAL_TEST_RESLICE_ORIENTATION": "axial"},
              flags=("--reslice",), doc_ms=1.25, doc_ratio=0.041,
              note="MPR 10 mm MIP, axial"),
        _case("reslice-1024-float-coronal", "ResliceMPR1024", "-", 1024,
              env={"VTK_METAL_TEST_RESLICE_TYPE": "float",
                   "VTK_METAL_TEST_RESLICE_ORIENTATION": "coronal"},
              flags=("--reslice",), doc_ms=1.03, doc_ratio=0.035,
              note="MPR 10 mm MIP, coronal"),
        _case("reslice-1024-float-sagittal", "ResliceMPR1024", "-", 1024,
              env={"VTK_METAL_TEST_RESLICE_TYPE": "float",
                   "VTK_METAL_TEST_RESLICE_ORIENTATION": "sagittal"},
              flags=("--reslice",), doc_ms=1.15, doc_ratio=0.038,
              note="MPR 10 mm MIP, sagittal"),
        _case("reslice-2048-float-axial", "ResliceMPR2048", "-", 2048, height=1536,
              env={"VTK_METAL_TEST_RESLICE_TYPE": "float",
                   "VTK_METAL_TEST_RESLICE_ORIENTATION": "axial"},
              flags=("--reslice",), doc_ms=2.33, doc_ratio=0.028,
              note="MPR 10 mm MIP, 512x512x160 float, axial"),
    ]


def _cases_standard() -> list[Case]:
    out = _cases_quick()
    out += [
        _case("nifti-2048-sd4", "NIFTIVolume", "4", 2048, requires="nifti",
              doc_ms=9.52, doc_ratio=0.81, note="handoff Sep5"),
        _case("nifti-2048-sd05", "NIFTIVolume", "0.5", 2048, requires="nifti",
              doc_ms=48.69, doc_ratio=0.93, note="handoff Sep5 (post-cull)"),
        _case("dicom-y-2048-sd4", "DICOMVolume", "4", 2048,
              env={"VTK_METAL_TEST_VOLTRANSPOSE_AXIS": "y"}, requires="dicom",
              doc_ms=10.74, note="S29"),
        _case("dicom-y-2048-sd05", "DICOMVolume", "0.5", 2048,
              env={"VTK_METAL_TEST_VOLTRANSPOSE_AXIS": "y"}, requires="dicom",
              doc_ms=35.0, note="pre-Dec 094c0a95 (j0 34.9; recovered)"),
        _case("dicom-auto-1024-sd4", "DICOMVolume", "4", 1024,
              requires="dicom", doc_ms=8.83, doc_ratio=0.23,
              note="S28 auto-X"),
        _case("dicom-auto-1024-sd05", "DICOMVolume", "0.5", 1024,
              requires="dicom", doc_ms=15.8, note="post-cull auto-X (094 ref 15.8)"),
    ]
    out += _poly_cases()
    out += _reslice_cases()
    return out


def _cases_full() -> list[Case]:
    out = _cases_standard()
    out += [
        _case("nifti-4096-sd4", "NIFTIVolume", "4", 4096, requires="nifti",
              doc_ms=28.81, note="S29 (pre-cull, long)"),
        _case("dicom-y-4096-sd4", "DICOMVolume", "4", 4096,
              env={"VTK_METAL_TEST_VOLTRANSPOSE_AXIS": "y"}, requires="dicom",
              doc_ms=27.77, note="S29 (long)"),
        _case("nifti-1024-sd2", "NIFTIVolume", "2", 1024, requires="nifti",
              doc_ms=6.74, note="S37 (pre-cull)"),
        _case("nifti-1024-sd4-az45", "NIFTIVolume", "4", 1024,
              env={"VTK_METAL_TEST_CAM_AZ": "45"}, requires="nifti",
              note="oblique view"),
        _case("dicom-y-1024-sd4-az45", "DICOMVolume", "4", 1024,
              env={"VTK_METAL_TEST_VOLTRANSPOSE_AXIS": "y",
                   "VTK_METAL_TEST_CAM_AZ": "45"}, requires="dicom",
              note="oblique view"),
        _case("dicom-1024-sd4-skin", "DICOMVolume", "4", 1024,
              env={"VTK_METAL_TEST_PRESET": "SkinOnBlue"}, requires="dicom",
              doc_ms=5.53, note="S29 SkinOnBlue"),
        _case("dicom-1024-sd4-darkbone", "DICOMVolume", "4", 1024,
              env={"VTK_METAL_TEST_PRESET": "DarkBone"}, requires="dicom",
              doc_ms=3.51, note="S29 DarkBone"),
        _case("synth-1024-sd4", "SynthVolume", "4", 1024,
              env={"VTK_METAL_TEST_SYNTH": "ramp"}, note="S36 fixture"),
    ]
    return out


PROFILES = {
    "quick": _cases_quick,
    "standard": _cases_standard,
    "full": _cases_full,
}


def _clean_env() -> dict[str, str]:
    env = dict(os.environ)
    for key in list(env):
        if key.startswith("VTK_METAL_TEST_") or key in ("METAL_ITER", "METAL_PROBE"):
            del env[key]
    env.update(BASE_ENV)
    return env


def _run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, text=True, **kwargs)


def _git_output(*args: str) -> Optional[str]:
    try:
        return _run(["git", "-C", str(REPO), *args], capture_output=True,
                    check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _machine_info() -> dict[str, str]:
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
    }
    for key, cmd in (
        ("os", ["sw_vers", "-productVersion"]),
        ("cpu", ["sysctl", "-n", "machdep.cpu.brand_string"]),
        ("model", ["sysctl", "-n", "hw.model"]),
    ):
        try:
            info[key] = _run(cmd, capture_output=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return info


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def _as_text(value) -> str:
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return value or ""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_nifti(user: Optional[str]) -> Optional[Path]:
    candidates: list[Path] = []
    if user:
        p = Path(user).expanduser()
        candidates.append(p)
        candidates.append(Path(str(p) + ".gz"))
        if p.suffix == ".gz":
            candidates.append(Path(str(p)[:-3]))
    else:
        candidates.extend(NIFTI_DEFAULTS)
    seen: set[Path] = set()
    for p in candidates:
        if p in seen:
            continue
        seen.add(p)
        if p.is_file():
            return p
    return None


def _resolve_dicom(user: Optional[str]) -> Optional[Path]:
    p = Path(user).expanduser() if user else DICOM_DEFAULT
    return p if p.is_dir() else None


def _check_sources(binary: Path, allow_stale: bool) -> Optional[str]:
    if not binary.is_file():
        return f"missing benchmark binary: {binary}"
    if allow_stale:
        return None
    b_mtime = binary.stat().st_mtime
    newer = [str(p.relative_to(REPO)) for p in SOURCE_FILES
             if p.is_file() and p.stat().st_mtime > b_mtime]
    if newer:
        return ("benchmark binary is older than: " + ", ".join(newer)
                + "\nRebuild with: cmake --build "
                + str(DEFAULT_BUILD_DIR)
                + f" --target {BIN_NAME} -j$(sysctl -n hw.ncpu)")
    return None


_CELL_RE = re.compile(r"^(?P<v>[0-9]+(?:\.[0-9]+)?)(?:±(?P<s>[0-9]+(?:\.[0-9]+)?))?$")


def _parse_cell(token: str) -> tuple[Optional[float], Optional[float]]:
    if token == "-":
        return None, None
    m = _CELL_RE.match(token)
    if not m:
        raise ValueError(f"unrecognized timing cell: {token!r}")
    return float(m.group("v")), float(m.group("s") or 0.0)


def _parse_bench(text: str, scene: str) -> dict[str, Optional[float]]:
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines)
                  if line.startswith("Benchmark (")), None)
    if start is None:
        raise ValueError("no 'Benchmark (' section in output")
    for line in lines[start + 1:]:
        parts = line.strip().split()
        if len(parts) != 6 or parts[0] != scene:
            continue
        gl, gl_std = _parse_cell(parts[1])
        metal, metal_std = _parse_cell(parts[3])
        ratio = None if parts[5] == "-" else float(parts[5])
        if metal is None:
            continue
        if gl is not None:
            ratio = metal / gl
        return {
            "gl_ms": gl,
            "gl_std_ms": gl_std,
            "metal_ms": metal,
            "metal_std_ms": metal_std,
            "ratio": ratio,
        }
    raise ValueError(f"scene {scene!r} not found in benchmark table")


def _run_case(case: Case, binary: Path, args: argparse.Namespace,
              dicom: Optional[Path], nifti: Optional[Path],
              run_dir: Path, index: int, total: int) -> dict:
    env = _clean_env()
    env.update(case.env_dict())
    if case.sd and case.sd != "-":
        env["VTK_METAL_TEST_SAMPLE_DISTANCE"] = case.sd

    with tempfile.TemporaryDirectory(prefix="metal_bench_") as out_dir:
        cmd = [
            str(binary), "--bench", "--scene", case.scene,
            "--frames", str(args.frames), "--reps", str(args.reps),
            "--size", f"{case.size}x{case.height or case.size}", "--warmup", "0",
            "--out", out_dir,
        ]
        if case.complexity:
            cmd += ["--complexity"]
        if case.flags:
            cmd += list(case.flags)
        if args.metal_only:
            cmd += ["--backend", "metal"]
        if case.requires == "dicom" and dicom is not None:
            cmd += ["--dicom", str(dicom)]
        if case.requires == "nifti" and nifti is not None:
            cmd += ["--nifti", str(nifti)]
        print(f"[{index}/{total}] {case.name} ...", flush=True)
        try:
            proc = _run(cmd, cwd=str(REPO), env=env, capture_output=True,
                        timeout=args.timeout)
        except subprocess.TimeoutExpired as exc:
            log = _as_text(exc.stdout) + _as_text(exc.stderr)
            (run_dir / f"{index:02d}-{case.name}.log").write_text(log)
            raise RuntimeError(f"{case.name}: timed out after {args.timeout}s") from exc

    log_path = run_dir / f"{index:02d}-{case.name}.log"
    log = proc.stdout + ("\n[stderr]\n" + proc.stderr if proc.stderr else "")
    log_path.write_text(log)
    if proc.returncode != 0:
        tail = "\n".join(log.splitlines()[-20:])
        raise RuntimeError(f"{case.name}: harness exited {proc.returncode}\n{tail}")

    timings = _parse_bench(proc.stdout, case.scene)
    result = {
        "scene": case.scene,
        "sample_distance": case.sd,
        "size": case.size,
        "height": case.height or case.size,
        "env": case.env_dict(),
        "flags": list(case.flags),
        "doc_ms": case.doc_ms,
        "doc_ratio": case.doc_ratio,
        "doc_note": case.note,
        **timings,
        "log": _rel(log_path),
    }
    metal = timings["metal_ms"]
    gl = timings["gl_ms"]
    ratio = timings["ratio"]
    extra = f" metal={metal:.2f}ms"
    if gl is not None:
        extra += f" gl={gl:.2f}ms"
    if ratio is not None:
        extra += f" M/GL={ratio:.3f}"
    print(f"    ->{extra}")
    return result


def _summarize(args: argparse.Namespace, build_dir: Path, binary: Path,
               cases: list[Case], results: dict[str, dict],
               run_dir: Path) -> dict:
    git_head = _git_output("rev-parse", "--short", "HEAD")
    git_dirty = bool(_git_output("status", "--porcelain"))
    return {
        "schema": 1,
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "git_head": git_head,
        "git_dirty": git_dirty,
        "machine": _machine_info(),
        "build_dir": str(build_dir),
        "binary": str(binary),
        "binary_sha256": _sha256(binary),
        "binary_mtime": _dt.datetime.fromtimestamp(
            binary.stat().st_mtime, _dt.timezone.utc).isoformat(timespec="seconds"),
        "config": {
            "profile": args.profile,
            "frames": args.frames,
            "reps": args.reps,
            "metal_only": args.metal_only,
            "base_env": BASE_ENV,
        },
        "cases": {c.name: results[c.name] for c in cases},
        "run_dir": _rel(run_dir),
    }


def _fmt_delta(cur: Optional[float], base: Optional[float]) -> str:
    if cur is None or base in (None, 0):
        return "-"
    return f"{(cur - base) / base * 100.0:+.1f}%"


def _noise_pct(base: dict, cur: dict, key: str) -> float:
    b = base.get(f"{key}_ms")
    c = cur.get(f"{key}_ms")
    bs = base.get(f"{key}_std_ms") or 0.0
    cs = cur.get(f"{key}_std_ms") or 0.0
    if not b or b <= 0:
        return 0.0
    return 300.0 * ((bs * bs + cs * cs) ** 0.5) / b


def _compare(base: dict, cur: dict, tol: float,
             metal_only: bool) -> tuple[list[str], list[str]]:
    failures: list[str] = []
    warnings: list[str] = []
    base_cases = base.get("cases", {})
    cur_cases = cur.get("cases", {})

    if base.get("machine") != cur.get("machine"):
        warnings.append("machine info differs from baseline")
    bc = base.get("config", {})
    cc = cur.get("config", {})
    if (bc.get("frames"), bc.get("reps")) != (cc.get("frames"), cc.get("reps")):
        warnings.append(
            f"baseline was {bc.get('frames')}f x {bc.get('reps')} reps, "
            f"current is {cc.get('frames')}f x {cc.get('reps')} reps")

    for name in sorted(set(base_cases) | set(cur_cases)):
        b = base_cases.get(name)
        c = cur_cases.get(name)
        if b is None:
            warnings.append(f"{name}: not in baseline")
            continue
        if c is None:
            warnings.append(f"{name}: not measured in current run")
            continue

        bm = b.get("metal_ms")
        cm = c.get("metal_ms")
        br = b.get("ratio")
        cr = c.get("ratio")
        md = (cm - bm) / bm * 100.0 if bm and cm is not None else None
        rd = (cr - br) / br * 100.0 if br and cr is not None else None
        threshold = max(tol, _noise_pct(b, c, "metal"))
        status = "PASS"
        if md is not None and md > threshold:
            if metal_only or b.get("ratio") is None:
                status = "FAIL"
                failures.append(f"{name}: Metal {md:+.1f}% > {threshold:.1f}%")
            elif rd is not None and rd > threshold:
                status = "FAIL"
                failures.append(
                    f"{name}: Metal {md:+.1f}% and M/GL {rd:+.1f}% "
                    f"> {threshold:.1f}%")
            else:
                status = "WARN"
                warnings.append(
                    f"{name}: Metal {md:+.1f}% up but M/GL stable "
                    f"({rd:+.1f}%), likely thermal/background load")
        elif rd is not None and rd > threshold:
            status = "WARN"
            warnings.append(
                f"{name}: M/GL {rd:+.1f}% up but Metal {md:+.1f}% "
                f"(GL may have improved)")
        br_s = f"{br:7.3f}" if br is not None else f"{'-':>7s}"
        cr_s = f"{cr:7.3f}" if cr is not None else f"{'-':>7s}"
        print(f"  {name:28s} {bm:8.2f} {cm:8.2f} {_fmt_delta(cm, bm):>8s}"
              f" {br_s} {cr_s} {_fmt_delta(cr, br):>8s}  {status}")
    return failures, warnings


def _print_results(cur: dict, show_doc: bool) -> None:
    print()
    if show_doc:
        print(f"  {'case':28s} {'metal ms':>9s} {'gl ms':>9s} "
              f"{'M/GL':>7s} {'doc ms':>7s} {'dDoc':>8s}  note")
    else:
        print(f"  {'case':28s} {'metal ms':>9s} {'gl ms':>9s} {'M/GL':>7s}")
    for name, r in cur["cases"].items():
        metal = r.get("metal_ms")
        gl = r.get("gl_ms")
        ratio = r.get("ratio")
        gl_s = f"{gl:9.2f}" if gl is not None else f"{'-':>9s}"
        ratio_s = f"{ratio:7.3f}" if ratio is not None else f"{'-':>7s}"
        if show_doc:
            doc = r.get("doc_ms")
            ddoc = _fmt_delta(metal, doc) if doc and metal is not None else "-"
            doc_s = f"{doc:7.2f}" if doc is not None else f"{'-':>7s}"
            print(f"  {name:28s} {metal:9.2f} {gl_s} {ratio_s}"
                  f" {doc_s} {ddoc:>8s}  {r.get('doc_note', '')}")
        else:
            print(f"  {name:28s} {metal:9.2f} {gl_s} {ratio_s}")


def _save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True))
    tmp.replace(path)


def _load_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot read baseline {path}: {exc}") from exc
    if data.get("schema") != 1:
        raise RuntimeError(f"unsupported baseline schema in {path}: {data.get('schema')}")
    return data


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark Metal vs GL rendering scenes and compare to a saved baseline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR,
                        help=f"build tree (default: {DEFAULT_BUILD_DIR})")
    parser.add_argument("--dicom", help="DICOM directory")
    parser.add_argument("--nifti", help="NIFTI file (.nii or .nii.gz)")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="standard",
                        help="case matrix (default: standard)")
    parser.add_argument("--frames", type=int, default=20,
                        help="timed frames per rep (default: 20)")
    parser.add_argument("--reps", type=int, default=3,
                        help="fresh-window repeats per case (default: 3)")
    parser.add_argument("--tolerance", type=float, default=10.0,
                        help="regression tolerance in percent (default: 10)")
    parser.add_argument("--metal-only", action="store_true",
                        help="skip GL and compare Metal ms only (faster, thermal-sensitive)")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE,
                        help=f"baseline JSON (default: {DEFAULT_BASELINE})")
    parser.add_argument("--save", action="store_true",
                        help="write this run as the baseline")
    parser.add_argument("--compare", action="store_true",
                        help="compare this run with --baseline")
    parser.add_argument("--build", action="store_true",
                        help=f"build the {BIN_NAME} target before running")
    parser.add_argument("--allow-stale", action="store_true",
                        help="run even if the binary is older than the shader/mapper sources")
    parser.add_argument("--require-datasets", action="store_true",
                        help="fail instead of skipping cases whose dataset is missing")
    parser.add_argument("--timeout", type=int, default=900,
                        help="per-case timeout in seconds (default: 900)")
    parser.add_argument("--no-doc", action="store_true",
                        help="do not print the informational latest-doc reference column")
    parser.add_argument("--case", action="append", default=[],
                        metavar="SUBSTR",
                        help="only run cases whose name contains SUBSTR (repeatable)")
    parser.add_argument("--list", action="store_true",
                        help="list the selected cases and exit")
    args = parser.parse_args(argv)

    if args.save and args.compare:
        parser.error("--save and --compare are mutually exclusive")

    cases = PROFILES[args.profile]()
    if args.case:
        cases = [c for c in cases if any(s in c.name for s in args.case)]
        if not cases:
            parser.error("--case matched no cases")
    if args.list:
        print(f"profile: {args.profile}")
        print(f"  {'case':28s} {'scene':24s} {'SD':>5s} {'size':>9s} {'needs':>6s}"
              f" {'doc ms':>7s} {'doc M/GL':>8s}  note")
        for c in cases:
            doc_ms = f"{c.doc_ms:7.2f}" if c.doc_ms is not None else f"{'-':>7s}"
            doc_r = f"{c.doc_ratio:8.3f}" if c.doc_ratio is not None else f"{'-':>8s}"
            size = f"{c.size}x{c.height}" if c.height else str(c.size)
            print(f"  {c.name:28s} {c.scene:24s} {c.sd:>5s} {size:>9s}"
                  f" {c.requires or '-':>6s} {doc_ms} {doc_r}  {c.note}")
        return 0

    build_dir = args.build_dir.expanduser().resolve()
    binary = build_dir / "bin" / BIN_NAME
    if not (build_dir / "CMakeCache.txt").is_file():
        print(f"error: {build_dir} is not a configured build tree", file=sys.stderr)
        print("run ./macos_metal_build.sh --resume --tests first", file=sys.stderr)
        return 2

    if args.build:
        cmd = ["cmake", "--build", str(build_dir), "--target", BIN_NAME,
               "-j", str(os.cpu_count() or 4)]
        print("building:", " ".join(cmd), flush=True)
        try:
            _run(cmd, check=True)
        except subprocess.CalledProcessError as exc:
            return exc.returncode or 1

    stale = _check_sources(binary, args.allow_stale)
    if stale:
        print(f"error: {stale}", file=sys.stderr)
        return 2

    dicom = _resolve_dicom(args.dicom)
    nifti = _resolve_nifti(args.nifti)
    print(f"binary: {binary}")
    print(f"dicom:  {dicom or 'MISSING'}")
    print(f"nifti:  {nifti or 'MISSING'}")
    if args.dicom and dicom is None:
        print(f"error: DICOM directory not found: {args.dicom}", file=sys.stderr)
        return 2
    if args.nifti and nifti is None:
        print(f"error: NIFTI file not found: {args.nifti}", file=sys.stderr)
        return 2

    runnable: list[Case] = []
    for case in cases:
        if case.requires == "dicom" and dicom is None:
            msg = f"skipping {case.name}: DICOM dataset missing"
            if args.require_datasets:
                print(f"error: {msg}", file=sys.stderr)
                return 2
            print(f"warning: {msg}", file=sys.stderr)
            continue
        if case.requires == "nifti" and nifti is None:
            msg = f"skipping {case.name}: NIFTI dataset missing"
            if args.require_datasets:
                print(f"error: {msg}", file=sys.stderr)
                return 2
            print(f"warning: {msg}", file=sys.stderr)
            continue
        runnable.append(case)
    if not runnable:
        print("error: no runnable cases (missing datasets?)", file=sys.stderr)
        return 2

    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = build_dir / "bench_runs" / stamp
    n = 1
    while run_dir.exists():
        n += 1
        run_dir = build_dir / "bench_runs" / f"{stamp}-{n}"
    run_dir.mkdir(parents=True)

    results: dict[str, dict] = {}
    try:
        for i, case in enumerate(runnable, 1):
            results[case.name] = _run_case(case, binary, args, dicom, nifti,
                                           run_dir, i, len(runnable))
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        print(f"logs: {run_dir}", file=sys.stderr)
        return 1

    summary = _summarize(args, build_dir, binary, runnable, results, run_dir)
    summary_path = run_dir / "summary.json"
    _save_json(summary_path, summary)
    print(f"\nraw logs: {run_dir}")
    print(f"summary:  {summary_path}")

    if args.save:
        _save_json(args.baseline.expanduser(), summary)
        print(f"baseline saved: {args.baseline.expanduser()}")
        if summary["git_dirty"]:
            print("note: baseline saved from a dirty tree (git_dirty=true)",
                  file=sys.stderr)

    if args.compare:
        baseline_path = args.baseline.expanduser()
        if not baseline_path.is_file():
            print(f"error: baseline not found: {baseline_path}", file=sys.stderr)
            print("create one with --save first", file=sys.stderr)
            return 2
        try:
            base = _load_json(baseline_path)
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"\ncompare against: {baseline_path}")
        print(f"  {'case':28s} {'base':>8s} {'cur':>8s} {'dMetal':>8s} "
              f"{'baseR':>7s} {'curR':>7s} {'dRatio':>8s}  status")
        failures, warnings = _compare(base, summary, args.tolerance, args.metal_only)
        if not args.no_doc:
            _print_results(summary, show_doc=True)
        for warning in warnings:
            print(f"warning: {warning}", file=sys.stderr)
        if failures:
            print(f"\nFAIL: {len(failures)} regression(s) beyond "
                  f"{args.tolerance:.1f}% tolerance", file=sys.stderr)
            for failure in failures:
                print(f"  {failure}", file=sys.stderr)
            return 1
        print(f"\nPASS: no Metal/ratio regression beyond "
              f"{args.tolerance:.1f}% (noise-aware)")
        return 0

    _print_results(summary, show_doc=not args.no_doc)
    print("\nDoc refs are the latest post-cull handoff/S31 numbers "
          "(informational); use --save/--compare for a same-machine gate.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
