# Metal Reslice Optimization Report — 2027-01-02

## Scope

Performance follow-up on the Metal `vtkImageResliceMapper` after the affine
axes / nonlinear warp / offscreen parity work (`0834acfae5`, `90008bd562`) and
the fast affine clamp path (`5b7fed295d`). The goal was to recover and exceed
the pre-change `ResliceMPR` benchmark timings without regressing CPU parity.

Baseline commit for the measurements below: `5b7fed295d`.

## Outcome

Warm interleaved A/B against `5b7fed295d` (same host, same build tree, 4
alternating rounds, 50 frames x 5 reps, `--metal-only`, `ResliceMPR1024` /
`ResliceMPR2048`):

| Case | Baseline | Final | Delta |
|---|---:|---:|---:|
| `reslice-1024-float` (10 mm MIP, oblique) | 0.970 ms | 0.710 ms | -26.8% |
| `reslice-1024-float-mean` (10 mm mean) | 0.970 ms | 0.715 ms | -26.3% |
| `reslice-1024-uint16` (10 mm MIP) | 0.970 ms | 0.690 ms | -28.9% |
| `reslice-1024-uint8` (10 mm MIP) | 0.960 ms | 0.630 ms | -34.4% |
| `reslice-2048-float` (10 mm MIP) | 2.135 ms | 1.685 ms | -21.1% |
| `reslice-2048-uint16` (10 mm MIP) | 2.025 ms | 1.560 ms | -23.0% |

Timings settle after the first process run; a cold GPU clock makes the first
invocation of `reslice-1024-float` in an isolated suite read ~1.0-1.6 ms.
Back-to-back runs give the ~0.7 ms values above. The standalone
`TestMetalImageReslice` harness has different host overhead and is not the
source of the ~1 ms baseline numbers.

## Changes

1. **Interior straight-line slab loop + invariant hoisting**
   - Hoisted `1/dims`, texture-coordinate offset, and combined scalar
     scale/offset out of the per-pixel scalar loop.
   - Added an interior fast loop when the first and last slab samples are both
     inside the volume bounds (`allInside`), avoiding per-sample bounds checks
     and `valid`/`first`/`last` bookkeeping. Boundary pixels retain the checked
     loop.
   - Kept the generic warp / mirror / wrap / perspective path unchanged.

2. **Dedicated fast fullscreen fragment shader**
   - Added `fragment_mpr_reslice_fast_main` and dedicated PSOs (`FastPipeline`,
     `FastDepthOnlyPipeline`) selected when the render is fullscreen,
     scalar-component, affine, clamp-border, no-warp, and has no clipping
     planes.
   - The fast shader drops the generic component path, warp sampler, prepass
     branch, clipping-plane test, and the homogeneous divide for `basePos`
     (affine output-to-input has row 3 = `(0, 0, 0, 1)`).
   - Generic PSOs remain for clipping, multi-component, warp, wrap/mirror, and
     offscreen resample passes.

3. **Slab-mode PSO specialization + texture-space stepping**
   - Added `fc_reslice_slab_mode [[function_constant(52)]]`; the mapper lazily
     creates separate fast PSOs for min/max/mean/sum (indices 0-3) so each PSO
     only accumulates what its mode needs (min, max, or first/last/sum).
   - Interior sampling now steps in normalized texture space
     (`tc = tcBase + k * tcStep`) instead of recomputing the input position and
     dividing by `dims` per sample.

4. **Default grayscale LUT fast path**
   - Detects the default base `vtkScalarsToColors` grayscale ramp (no property
     LUT, alpha >= 1) and uses the analytic window/level grayscale mapping
     instead of baking and sampling a 4096-entry LUT texture.
   - This also improved CPU parity for the default LUT cases (for example
     `oblique-linear-single` meanAbs 0.0182 -> 0.0126; nearest 0.0141 ->
     0.00136).

5. **Rejected experiment**
   - A further `fc_reslice_lut_gray [[function_constant(53)]]` specialization
     showed no consistent gain (mixed -5% to +2%, mostly noise) and doubled the
     fast PSO variant count; it was reverted. The analytic grayscale mapping
     from step 4 was kept.

## Verification

- `./build_macos_metal/bin/vtkMetalImageReslice` exits 0; all comparison cases
  pass. Default-LUT diffs improved; no regression in affine, nonlinear warp,
  offscreen, border, clipping, multi-component, or 2D slice cases.
- `ctest --test-dir build_macos_metal -R "VTK::RenderingMetalCxx"
  --output-on-failure -j 2`: 19/19 passed.
- Build warning unchanged (existing `vtkMetalGPUVolumeRayCastMapper.mm:9017`).

## Commands

```sh
cmake --build build_macos_metal --target vtkMetalImageReslice vtkMetalGLVisualComparison -j 2
./build_macos_metal/bin/vtkMetalImageReslice
ctest --test-dir build_macos_metal -R "VTK::RenderingMetalCxx" --output-on-failure -j 2
./run_macos_metal_bench.sh --profile standard --case reslice --metal-only --frames 50 --reps 3
```

## Files

- `Rendering/Metal/Shaders/MetalShaders.metal`
- `Rendering/Metal/vtkMetalImageResliceMapper.mm`
- `Rendering/Metal/PerformanceInvestigation/RESLICE_OPTIMIZATION_REPORT.md`

## Remaining headroom

- 2048² cases are mostly 3D texture sample latency/bandwidth bound (~1.6 ms for
  13 samples over 3.1M pixels); further meaningful gains would require changing
  sample count or filtering, which breaks CPU parity.
- 1024² cases are ~0.65-0.72 ms. Remaining specialization candidates (e.g.
  depth/clip/prepass function constants or LUT-mode variants) showed little
  measurable benefit in these experiments.
- Cold-start first-case timing remains dominated by GPU clock ramp; benchmark
  comparisons should warm the GPU or run interleaved A/B runs.
- Over-2048 volume support remains deferred; see
  `Rendering/Metal/PerformanceInvestigation/OVER_2048_VOLUME_PLAN.md`.
