# Cinematic Path Tracer — Review & Execution Plan (PT-only, Preview removed)

> **Status:** planning document. Code under review lives on branch
> `cinematic/milk-veil-opaque-fix`, tip `8eb89473f0` (2026-08-30), 27 commits
> ahead of `metal-cleanup-1`; not merged. All `path:line` references below are
> against that branch tip, not against `metal-cleanup-1`.

## 0. Decision

- **Keep:** the `PathTraced` volumetric path tracer (`volume_path_trace`,
  Woodcock delta/ratio tracking, NEE, ACES tonemap, running-mean accumulation).
- **Delete:** the `Preview` stylized DVR ("wax skin"). Do not reimport it.
- **Change default:** enabling cinematic must run PT, not Preview. Today
  `CinematicQualityValue = 0` (Preview), so `SetCinematicRendering(true)` alone
  silently runs the abandoned path.

The hardware-independent target remains the 632x826x574 / ~1.1 GB NIfTI brain
(`Synthesized_FLASH25_downsampled_200um.nii`, `float32`, 0.2 mm) rendered
without OSPRay/ANARI.

---

## 1. History boundary (why Preview is frozen)

Chronological order on `cinematic/milk-veil-opaque-fix` (see `git log --reverse`):

| Phase | Commits | Last |
|---|---|---|
| Preview DVR tuning | 15 `cinematic:` commits (2026-08-29/30) | `2acf9496dd` *cinematic: lock sCol — no TF grain in 8-hit skin* (2026-08-30 10:43) |
| Host cleanup (neutral) | `8933bf5129` *host cleanup — no look change* | — |
| Path tracer | 11 `PT` commits (`d7c7e01420..8eb89473f0`) | `8eb89473f0` *PT host fixes before merge* (2026-08-30 15:25) |

Preview was frozen ~4h40m before the branch tip; every later commit is PT. The
code still defaults to Preview, which is the mismatch this plan resolves.

---

## 2. Current PT architecture (as implemented)

Per frame, `vtkMetalGPUVolumeRayCastMapper::Render` (`mm:11409`) detects
`CinematicRendering && !selectionRender && !usePartitions && !cameraInside`,
ends the active render encoder, and dispatches one of two compute kernels:

- **PathTraced** (`volume_path_trace`, `MetalShaders.metal:9900`):
  - `synthesizeAtlasRay` reconstructs the primary ray per pixel.
  - Per bounce: `intersectBox` on `[0,1]^3`, `woodcock_delta` to a real
    collision, gradient/normal estimate, stochastic surface-vs-volume choice,
    NEE to one disk light with `woodcock_ratio_T` transmittance, HG or cosine
    bounce, Russian roulette after bounce 2.
  - Writes an HDR **sum** plus `spp` into an RGBA32F ping-pong target.
- **Tonemap** (`volume_cinematic_tonemap`, `:10103`): divides by `spp`, applies
  exposure + ACES + gamma 2.2, writes RGBA16F display.
- Host exposes the display texture via `ImageSampleColorTexture`; the renderer's
  Phase 3b blit composites it (`vtkMetalRenderer.mm:1044`).

Medium model: CPU builds a 1024-entry `float4` table `(sigma_t, albedo.rgb)` from
the opacity/color TFs (`mm:UpdateCinematicMediumTable`, ~8755); one global
majorant `max(sigma_t)*1.05` is uploaded.

Accumulation: host increments `CinematicAccumCount` up to `CinematicSamples`
(default 256 in the PT harness), resets on camera/TF/light/volume/quality/mapper
MTime change (`mm:10905-10970`), and ping-pongs A/B by frame parity.

---

## 3. Deletion inventory (Preview removal)

### 3.1 Shader (`Rendering/Metal/Shaders/MetalShaders.metal`)
Delete:
- `cinematic_march_core` (`:9566`)
- `kernel volume_compute_march_cinematic` (`:9728`)
- `cine_accum` (`:9560`)
- `kernel volume_cinematic_denoise` (`:9771`)
- `sample_opacity` (`:9523`), `optical_depth` (`:9529`)

Keep:
- `sample_blur` (`:9541`) — used by PT for the surface normal.
- All PT helpers (`hg_*`, `woodcock_*`, `sampleMedium*`, `halton_pt` or its
  replacement, `aces_tonemap`, `linear_to_srgb_pt`) and both PT kernels.

### 3.2 Host (`Rendering/Metal/vtkMetalGPUVolumeRayCastMapper.mm/.h`)
Delete:
- `DispatchCinematicCompute` (`mm:9160`) and the `isPT/else` split at the
  render gate (`mm:11414-11418`) — always dispatch PT.
- `GetOrCreateCinematicComputePipeline`, `EnsureCinematicResources` (or trim to
  only what PT needs), `CinematicComputePipelineCache`.
- Denoise path and members: `CinematicDenoiseTexture`,
  `CinematicDenoisePipeline`, `volume_cinematic_denoise` reference.
- Preview-only fields: `CinematicComputePipeline`, `CinematicPathTracePipeline`
  (never assigned; PSOs live in the caches), `CinematicGradientAtlas*` stubs
  and `EnsureCinematicGradientAtlas`/`ReleaseCinematicGradientAtlas`,
  `CinematicMediumTableTime` (written, never read).
- Plan aliases `VolumeFeature_Cinematic_PlanAlias`,
  `VolumeFeature_Denoise_PlanAlias`.

Rename/keep:
- `EnsureCinematicPTResources` -> `EnsureCinematicResources`.
- `GetOrCreatePathTracePipeline` -> the single cinematic builder.
- `DispatchCinematicPathTrace` -> `DispatchCinematic`.

### 3.3 API (`Rendering/Volume/vtkGPUVolumeRayCastMapper.h`, `Rendering/Core/vtkVolumeProperty.*`)
Delete (only Preview reads them; PT does not):
- `vtkVolumeProperty::SubsurfaceColor[3]`, `SubsurfaceStrength` (+DeepCopy/PrintSelf).
- `CinematicReach` uniform member (the base-class `GlobalIlluminationReach`
  stays for the existing non-cinematic GI path).
- `CinematicQuality` enum/accessors entirely (always PT), **or** keep the enum
  but flip the default to `PathTraced`. Recommendation: remove it; a path tracer
  with a "Preview" enum value that no longer exists is confusing.
- `CinematicDenoise` (unless 4.7 wires a real PT denoise; otherwise remove).
- Update the now-false doc comment "Samples/Bounces/Denoise are reserved ...
  do not affect the current DVR integrator" (`vtkGPUVolumeRayCastMapper.h:295`).

Keep:
- `CinematicRendering`, `CinematicSamples` (host running-mean cap),
  `CinematicMaxBounces`, `CinematicExposure`, `CinematicEnv`, `CinematicNEE`,
  `CinematicLightTop/Intensity/Radius`, `CinematicDensity`, and the PT light
  override block (`mm:10557`).

### 3.4 Harness (`Rendering/Metal/Testing/Cxx/TestMetalScenes.h`)
- Remove the `isPreview` branch; `VTK_METAL_TEST_CINEMATIC=1` either means PT or
  is rejected.
- Stop setting `SubsurfaceColor/Strength`; stop `SetCinematicDenoise(0)`.
- Remove the false "PT uses Halton jitter" comment unless Halton is implemented
  (see 5.7).

---

## 4. Correctness defects (fix before or with deletion)

Priority order. All must be green before considering the feature mergeable.

### 4.1 Fallback encodes into an ended encoder (crash) — HIGH
`mm:11409-11423`: the render encoder is ended before dispatch; if
`DispatchCinematic*` returns false, `BindEncoderResources(encoder, ...)` and
`DrawBlocks(encoder, ...)` reuse the dead encoder (`directPso` may also be null).
Fix: keep the encoder alive until dispatch succeeds, or reopen a valid pass for
the fallback; guard `directPso`.

### 4.2 Running mean stalls at the sample cap — HIGH
`MetalShaders.metal:9928-10090`: ping-pong parity is tied to
`CinematicAccumCount`, which stops incrementing at `CinematicSamples`. At the cap
`prev` freezes at sum(cap-1) and each frame rewrites `sum+L_new`, so the result
never converges and flickers between successive samples. Fix one of:
- stop issuing dispatches at cap; or
- update the mean incrementally (`sum = prev*(1-1/cap) + L/cap`) independent of
  parity; or
- ping-pong even at cap so the full sum advances.

### 4.3 PT texture-layout function constants wrong — HIGH
The PT dispatch rebuilds `featureMask` from uniforms only (`mm:8965-8990`), never
setting `VolumeFeature_VolRg8` / `VolumeFeature_VolTransposed`, so
`GetOrCreatePathTracePipeline` bakes `fc_volRg8=false`,
`fc_volTransposed=false` (`mm:8888`,`8890`) while `fc_volTransposedY` *is*
derived from `VolumeTextureAxisDepth` (`mm:8892`) — internally inconsistent for
Y-transpose. It also hardcodes `fc_linearInterpolation=YES` (`mm:8853`),
ignoring `vtkVolumeProperty` interpolation. Fix: derive all layout/interp
constants from the same state the standard `GetOrCreateVolumePipeline` uses; with
Preview deleted this becomes one builder.

### 4.4 Target case is excluded — HIGH (product)
`mm:11409` excludes `usePartitions`, `cameraInside`, and selection. The 1.1 GB
brain is a partitioned volume, so PT silently falls back unless it fits a single
block. Either support partitioned PT (grid-DDA over bricks, per-brick majorant)
or make the fallback explicit and loud.

### 4.5 Reset gate keyed on mapper `GetMTime()` — MEDIUM
`mm:10937`: any `Modified()` during render restarts accumulation every frame.
Replace with explicit dirty flags (camera/TF/light/volume/knobs) and verify
empirically that a still actually reaches `CinematicSamples` (see 5.8).

### 4.6 Denoise / dead uniforms — MEDIUM
`cinematicDenoise` and `cinematicSamples` are never read by MSL; PT has no
denoise. Decide: remove `CinematicDenoise`, or implement an unbiased/edge-aware
PT denoise explicitly and document it as post-process (quality trade).

### 4.7 Energy model — MEDIUM
Single-scattering albedo is the average TF color (`avgA`, `:9962`), decoupled
from `sigma_t` (from opacity); absorption is `xiAbsV > avgA` (`:10039`). This is
not energy-conserving with the medium table. Either derive `sigma_s = albedo*sigma_t`
and a true `sigma_a`, or document the current model as artistic and freeze it as
a deliberate look.

### 4.8 Surface/volume mixture weighting — MEDIUM
`w_surf` (`:9984`) selects the branch but neither branch divides by the selection
probability. This is unbiased only if the intended model is the convex mixture
`w*S + (1-w)*V`. Add a comment stating the intent, or correct the estimator.

### 4.9 Feature/robustness gaps — MEDIUM
- Cropping, blanking, mask, 2D TF, gradient-opacity and blend modes are ignored
  by the PT kernel.
- Only `lights[0]` is used; no MIS; env is only added on escape.
- No `IsRenderSupported`/`MaxMemoryInBytes` guard for 2xRGBA32F + display (x4 at
  `ImageSampleDistance < 1`).
- Iteration caps (1024) in both Woodcock helpers create a bias cliff.

### 4.10 No regression coverage — MEDIUM
Only env-gated visual runs (`VTK_METAL_TEST_CINEMATIC*`). Add at least one
baseline/seeded still test (see 6).

### 4.11 Low / hygiene
`halton_pt` computed but unused (`hv`, `:9937`); stale "Step 0: grey running-mean
test" comment over the real PT (`:9897`); dead gradient atlas and pipeline
members; ~150 lines of duplicated function-constant setup (collapses once
Preview is gone); denoise bit `1<<23` in the PSO key has no shader constant.

---

## 5. Performance plan (quality-preserving first)

Unbiased changes preserve the converged image; they change iteration counts and
variance only. Do these first. Order by expected impact.

### 5.1 Local/hierarchical majorant + empty-space skipping — BIGGEST WIN, UNBIASED
Problem: one global majorant = max sigma over the whole TF x1.05
(`UpdateCinematicMediumTable`). With default `ScalarOpacityUnitDistance = 1.0`
and ~165 mm extent, `sigma_max ~= 165/UV` => mean free path ~0.006 UV =>
roughly 150-250 null collisions per box crossing, repeated for every bounce and
every NEE shadow ray (each up to 1024 iterations). This dominates PT cost.

Approach:
- The PT dispatch already binds `MinMaxTexture`, `MinMaxBlockTexture`,
  `MinMaxSuperTexture` (indices 15-17) and the occupancy grid is already built
  for the DVR path. Use them:
  - skip any brick whose max sigma is 0 (exact empty-space skip);
  - run delta/ratio tracking with the brick's local upper bound.
- Precompute `sigmaMax(brickScalarMin, brickScalarMax)` per TF rebuild with a
  prefix-max over the 1024-entry sigma LUT so it stays exact for non-monotonic
  opacity TFs.
- Hierarchical: super-brick majorant -> block -> fine, refining near surfaces.

Any valid local upper bound keeps the estimator unbiased, so this is
quality-neutral in expectation and typically cuts null collisions by orders of
magnitude in mostly-empty brain volumes.

### 5.2 Shadow-ray acceleration — UNBIASED
Every scatter fires `woodcock_ratio_T` over ~1 UV; apply the same occupancy skip
and local majorant used for primary tracking. High leverage because NEE is per
scatter.

### 5.3 Gradient/normal atlas — NEAR-NEUTRAL
Each accepted hit runs `sample_blur` x6 (6x7 = 42 trilinear samples) + 6 raw
~= 48 sample ops per scatter (`:9967-9983`). The planned RGBA16F atlas
(N.xyz + gradient magnitude) reduces this to 1 fetch. Build it with the same
effective blur/Sobel to be quality-neutral; otherwise it is a near-neutral look
change and must be reviewed as such.

### 5.4 Batch spp per dispatch; tonemap/blit once — EXACT FOR STILLS
Today the host does `Render()` per spp: full PT dispatch + RGBA32F read/write +
tonemap + Phase 3b blit + `WaitForCompletion` each time. Loop K spp inside the
kernel keyed on sample index, and tonemap/blit only the final frame. Final still
is identical; Kx fewer passes, accumulation bandwidth, blits. Keep progressive
tonemap only for interactive display.

### 5.5 Reuse the collision scalar — EXACT
`woodcock_delta` computes `s` at the hit then discards it; `volume_path_trace`
re-fetches it (`:9960`). Return `s` in `WoodcockHit`.

### 5.6 Shrink the PT pipeline key — EXACT
Key only the function constants the PT kernel actually reads. Cropping, blanking,
blend mode, 2D TF, rectilinear etc. currently create useless PSO variants and
Metal compile hitches.

### 5.7 Variance reduction at equal cost (fewer spp for equal noise)
- Ray binning/compaction by first-hit or majorant (the plan's `RayBinClassify`)
  to reduce SIMT idle lanes from divergent Woodcock loops; or persistent threads
  that compact active rays per bounce.
- Actually use Halton/blue-noise (computed, currently unused) or stratify primary
  ray jitter per sample; lower variance => same noise at fewer spp.
- MIS for the constant environment (env NEE) to reduce escape-path variance.

### 5.8 Verify accumulation actually advances — BUG/PERF
If `GetMTime()` reset (4.5) fires per render, a 256-frame still is 256x1 spp:
same cost, far worse noise. Check first; it is the biggest perceived perf item.

### 5.9 Not quality-neutral (do not use if output must match)
Half-precision volume/accum, cheaper normals, fewer blur taps, skipping NEE,
reduced-precision sigma during tracking. These are look changes and require a
separate visual sign-off.

---

## 6. Validation

- **Correctness/perf guard:** assert `CinematicAccumCount` reaches
  `CinematicSamples` across repeated `Render()` calls with a frozen camera (catch
  4.2/4.5/5.8).
- **Baseline test:** add one seeded PT still (fixed camera/TF/light/seed,
  moderate spp) and compare with a stored baseline; keep the existing visual
  comparison harness.
- **Performance harness:** measure on/after each change at 512^2 and 2048^2,
  reporting ms/frame, mean Woodcock iterations/ray (primary and shadow), null
  collision ratio, and spp/s. Validate 5.1 with an iteration-count counter
  before/after.
- **Visual regression:** converged-image A/B for every "unbiased" change (aim:
  equal within noise at high spp); explicit sign-off for 5.3/5.9.

---

## 7. Suggested PR sequence

1. **Delete Preview + default to PT** (section 3), fix the pipeline-key layout /
   interpolation constants (4.3) in the now-single builder. No look change to PT.
2. **Fix crashes/accumulation** (4.1, 4.2, 4.5, 5.8) + add the accumulation
   assertion and the baseline test scaffold.
3. **Local majorant + empty-space skip** for primary and shadow rays (5.1, 5.2),
   with iteration-count instrumentation and a converged-image A/B.
4. **Gradient atlas** (5.3) behind a flag until visually signed off.
5. **Batch spp + single tonemap** (5.4), collision-scalar reuse (5.5), PSO key
   cleanup (5.6).
6. **Variance/coherence** (5.7) and partitioned-volume support (4.4).
7. **Energy model decision** (4.7) and feature-parity documentation (4.9).

---

## 8. Risks

- Deleting Preview drops the only "interactive-light" path; measure PT at low
  spp and decide whether interactive mode needs a cheap preview later (do not
  resurrect the old wax DVR silently).
- Local majorants must be true upper bounds; a wrong prefix-max produces
  energy loss (darkening) that looks like a tuning issue. Add the iteration-count
  and transmittance checks in 6.
- Function-constant regressions are easy to reintroduce; derive layout constants
  from one shared helper and assert pipeline keys in debug.
- Partitioned PT is a larger change than the rest; treat it as its own milestone
  so the single-block path can land first.
