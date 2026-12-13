# Metal Shader Analysis — Verification Report

- **Date:** 2026-12-12
- **Scope:** `Rendering/Metal/Shaders/MetalShaders.metal` (8658 lines, after the
  recent correctness/precision and raymarch-dedup work) and its C++ mirrors under
  `Rendering/Metal`.
- **Method:** source inspection against the current tree. Line references in
  §§1-4 are historical (they predate this branch's fixes); §5 uses current
  `MetalShaders.metal` line numbers. Shader compiles cleanly with
  `xcrun -sdk macosx metal -std=metal3.0` (only the pre-existing `currentT` /
  `useMinMax` unused-variable warnings).
- **Test context:** core (175/175), volume (97/97), and module (16/16) Metal suites
  pass; most issues below live on paths those suites do not exercise.

## Verdict

Most of the updated analysis is accurate about *what the code does*, but several
items are mislabeled as correctness bugs when they are performance-only or
currently unreachable, a few are wrong, and a few are OpenGL-parity behavior that
should not be changed. The two genuine output-affecting items in the original
verification are the **variant-9 batch latch** and the **glyph clip-position
transform**.

A second audit of the minified shader was reviewed on 2026-12-12. It surfaced one
crash-level issue not in the original list — the unchecked `segIndexMap` access
under `fc_segHop` — plus a baseline-only stale-gradient bug and several real
raymarch/variant gaps. It also contained high-severity false positives, notably
the claimed `[[flat]]` compile error and the claimed `VolumeMapperUniforms`
layout hazard. The full second-audit disposition is in §5; current source line
references are used there.

Legend:

- **Confirmed** — the code does what the analysis says and the issue is real.
- **Partially valid** — the observation is right but the stated impact/severity is not.
- **Latent** — real code hazard, but not reachable with current callers/defaults.
- **Performance only** — real inefficiency, output unchanged.
- **Incorrect / GL parity** — not a Metal bug; changing it would diverge from VTK GL.

---

## 1. Critical Bugs

### 1.1 Min-max block state encoding swap — Confirmed, but Performance only

Reducers write `allEmpty ? 1.0 : (allSolid ? 0.5 : 0.0)`
(`MetalShaders.metal:9353`, `:9399`). Readers decode `bsv > 0.75 → empty`,
`bsv < 0.25 → solid` (`:6214`, `:7036`). So `0.5` (solid) is read as mixed and
`0.0` (mixed) as solid — the swap is real.

Consequences are not correctness:

- mixed-as-solid only makes the preamble `break` and composite normally (`:6272`);
- solid-as-mixed costs one extra fine-lattice fetch then breaks (`:6289`);
- `curBlockSolid`/`solidRun` are assigned but never read (`:4721`, `:4722`,
  `:7006`, `:7036`), so the main walk does not act on the misclassification.

Impact: lost fine-level skipping (performance). Fix either the writer
(`allSolid ? 0.0 : 0.5`) or the reader states. Remove the dead
`curBlockSolid`/`solidRun` state while there.

### 1.2 `buildFlags` bit collision — Confirmed, Latent

`dbgMirror = (buildFlags & 2u) != 0u` (`:8964`) and
`useBlocks = (buildFlags & 2u) != 0u` (`:9016`) share bit 1. Both segment-build
call sites currently pass `buildFlags = 0`
(`vtkMetalGPUVolumeRayCastMapper.mm:10250-10252`, `:10727-10729`), so neither the
block leap nor the debug mirror is active. `dbgOut` is bound to
`DummyRectCoordsBuffer` at index 7 (`:10250`), so enabling bit 1 without a
correctly sized debug buffer would be an out-of-bounds write. Assign a separate
bit (or gate the mirror behind a function constant) before enabling block leaps.

### 1.3 Segment pool overflow when `segMeta.w > 16` — Confirmed, Latent

The builder stores at most 16 gaps in `segR0..segR3` (`:9062-9078`,
`:9119-9135`), but each append is guarded only by `cnt < segMeta.w`, and `cnt`
can exceed 16 when `segMeta.w > 16`, so `pool[base] = cnt` (`:9188`) claims more
words than were written (`need = 1 + cnt`, `:9173`). The CPU currently hardcodes
`maxGaps = 16` (`vtkMetalGPUVolumeRayCastMapper.mm:10225`, `:10702`), so this is
not reachable today. Cap with `min(segMeta.w, 16u)`.

### 1.4 Glyph clipping uses untransformed positions — Confirmed (correctness)

`computeGlyphVertex` sets `out.modelPos = pos` (prototype space, `:2519`) and
`shadeGlyphFragment` clips on it (`:2529`). Surface paths store raw model-space
positions (`:539`, `:593`), so the correct value is
`(glyphTransforms[instance_id] * float4(pos, 1.0)).xyz`. Do **not** fold in
`scene.modelMatrix`; that would diverge from the surface clipping convention.
No test covers clip planes plus instanced glyphs.

### 1.5 Batch overrun past `tTerminateMax`/opacity — Confirmed for variant 9 only

`MV9_COMPOSITE` composites every sample in the batch with no per-sample opacity
or `tTerminateMax` latch (`:5346-5958`); `MV9_ADVANCE` checks only after the whole
batch (`:5961-5968`). `maxSteps` is derived from the box traversal
(`maxSteps = ceil((p.tEnd - firstT)/stepSize)`, `:4444`), not from depth
termination, so up to 47 samples can composite behind opaque geometry in the
default variant 9.

The variant-8 **batch-8 consume** (variants 6/7 and variant 8 when a non-lean
feature forces the fallback) is not affected by this specific latch bug: it
latches `marchOpaque`/`marchDone` and gates accumulation with `suppressAccum`.
The separate variant-8 **lean unrolled fast path** (`:5953`) has its own,
different gap — it omits feature/blend-mode guards and has no per-tap exit
check — recorded in §5.1.

The `p.tEnd` half of the claim is bounded by `maxSteps`
(`ceil((p.tEnd - firstT)/stepSize)`, `:4559`), so a 48-wide batch cannot march
arbitrarily past the box exit. The narrower still-real issue is the CTP exit
face: the bounds check runs once per batch at `:5377`, while the batch can cross
`adjTexMin`/`adjTexMax` internally. The original overrun past `tTerminateMax`
and the opacity latch remains the most important output-affecting item here.

### 1.6 `fc_segHop` missed gaps — Confirmed, but output-safe

After a batch advances `i`, `if (i >= gE)` increments `segIdx` only once
(`:6066-6098`), and batch widths are not clamped to `gS - i`. Gap samples are
opacity-zero, so output remains correct; this is a missed optimization / logic
inefficiency, not corruption.

### 1.7 Descending rectilinear negative UVs — Likely real, unverified

`out[j] = -(float(lo) + pCoords)/n` and `-float(n-1)/n` (`:3777`, `:3782`);
the volume samplers are `address::clamp_to_edge` (`:16-17`), so negative
coordinates clamp to 0. The GL reference instead applies a single global
`sign(in_cellSpacing[0]) * ijkTexCoord`
(`vtkVolumeShaderComposer.h:2684`), and its descending handling is itself
questionable. Needs a descending-grid test before treating this as confirmed.
The reverse binary search itself is correct for the non-negative ascending
index; only the leading sign is suspect.

### 1.8 Superblock stride divide-by-zero — Confirmed, Latent

`bpsI = 64 / bsI` (`:6013`) is 0 when `mmBlockSizeCells > 64` (then
`invBps = 1/0`), and the marcher hardcodes 64 cells per super-block
(`:6231-6233`, `:7074-7076`) while the CPU derives
`blocksPerSuper = max(1, 64 / blockSize)`
(`vtkMetalGPUVolumeRayCastMapper.mm:6435`). Default block size 8 is safe; guard
against `bsI > 64` and non-divisors.

---

## 2. Rendering & Math Bugs

### 2.1 Two-sided volume specular — Confirmed

`computeVolumeLighting` negates `nDotL` for two-sided lighting but not `normal`,
then computes `r = normalize(normal * (2*nDotL) - toLight)` with the unflipped
normal (`:4120-4135`). `computePhongLightingVolumeFast` correctly computes `r`
before flipping `nDotL` (`:4023-4033`). Fix by flipping `normal` together with
`nDotL`, or by computing `r` before the flip.

### 2.2 Glyph no-normal backface normals / NaN — Partially valid

The derivative normal is oriented to the camera (`:2549-2557`) and then flipped
again for backfaces (`:2558`). For a backfacing triangle that second flip is
consistent with producing the outward geometric normal, so "backfaces are unlit"
needs a test to confirm. The NaN concern is real: for glyph points/lines without
normals, `cross(dfdx, dfdy)` can be zero and `normalize()` yields NaN.

### 2.3 MV9 blanking semantics — Confirmed

`MV9_COMPOSITE`/`MV9_COMPOSITE_LOOP` sample the center plus a neighbor at the
same position for `blankingMode <= 1.5` (`:5358-5367`, `:5665-5674`), check only
the cell channel (`.y`) for mode 0, and never test the six neighbors. The standard
loop tests center + 6 neighbors and treats mode 0 as both channels
(`:7188-7208`). This is wrong for variant 9 + blanking only.

### 2.4 Empty-space coordinate mismatch — Likely real

The skip distance divides `distToEdge` (cell fraction) by
`abs(rayDir) * mmDimF` (`:6290-6301`, `:7062-7065`, `:9100-9103`) while the
sample position advances by `evalStep`. These are equivalent only when
`evalStep == rayDir * stepSize` (identity `volumeToTexture`). With rotation,
non-uniform scale, or sub-brick transforms the skip distances/signs can be off.
The analysis's proposed fix is correct: compute steps-to-face in texture space
from `evalStep`, e.g. `distToEdge / (abs(evalStep) * mmDimF)`, or fold the
texture scaling into the skip math. Needs a non-identity volume-transform test.

### 2.5 `sampleVolumeTexel` transposed / RG8 gaps — Confirmed

`sampleVolumeScalar` swizzles for transposed uploads (`:3615-3623`), but
`sampleVolumeTexel` does not (`:3647-3677`). It is used by dependent RGBA/LA
(`:7148`), `computeDensityGradientFast` (`:3945`), and
`computeGradientsAllComponents` (`:3995`), so those paths are wrong for
transposed volumes. Separately, `fc_gradNearest` reads `.r` directly
(`:3880-3885`) instead of routing through `sampleVolumeScalarRG8Pair`, so the
gradient is wrong when `fc_volRg8` is also set (it does still swizzle).

### 2.6 Perspective/division claims — Mostly GL parity, plus robustness

- `viewDir = normalize(-viewPos)` (`:293`) matches GL exactly
  (`vtkOpenGLPolyDataMapper.cxx:1005`); the parallel-projection suggestion is a
  deliberate divergence from VTK GL, not a bug.
- No zero-attenuation guard (`:324`) and `pow(0,0)` also exist in GL
  (`vtkOpenGLPolyDataMapper.cxx:1344`, `:1309`); parity.
- Robustness: `clip.xy/clip.w` is divided without a `w > 0` guard in
  `vertex_point_shaped_main` (`:1266`), `vertex_thick_line_main` (`:1470-1471`),
  `vertex_round_cap_line_main` (`:1565-1566`), `vertex_miter_join_line_main`
  (`:1631-1647`, `:1664-1665`), and the indexed-edge window positions
  (`vertex_main_indexed`, `:616-619`). Only matters for primitives crossing the
  camera plane. The review's five-function list is accurate.
- `lineDerivativeNormal` divides by `length(abs(fdx)+abs(fdy))` (`:863`);
  zero-derivative fragments produce NaN.

### 2.7 Grid traversal — Partially valid

- The `+0.5` is only in the IGN-jitter branch (`:8595`); blue-noise uses raw
  `in.position.xy`. The earlier blanket statement is inaccurate for the default
  blue-noise path.
- Confirmed: marching `marchSegment` per brick breaks non-composite blend modes.
  `firstBlendSample` is local to `marchVolumeUnified` (`:4663`), `finalColor` is
  computed from the local MIP/MinIP/average/additive accumulators
  (`:7647-7731`), and `marchSegment` overwrites the caller's accumulated values
  (`:7906-7907`) — so the last brick wins. Composite is fine because the prior
  accumulation is passed in.

### 2.8 RTT parallel `tStart` — Plausible, conditional

`fragment_volume_rtt_main` uses `tStart = parallel ? 0.0 : dot(entry-camera, dir)`
(`:8319`), unlike the main/atlas paths which always use the entry dot product
(`:7822`, `:8762`). With `rayOrigin = localPos` (proxy entry) this is usually
equivalent, but it ignores the clipping-plane-adjusted `entryPoint` produced by
`setupVolumeRay` (`:4245-4261`). Worth testing parallel + clipping.

### 2.9 `computePhongLightingVolumeFast` specular clamp — Confirmed artifact

The `vDotR > 0.5h` fast skip (`:4036-4041`) is fine for typical shininess but
creates a visible ring at low shininess (e.g. 1), since `0.5^1` is not
negligible.

### 2.10 `fragment_peel` epsilon — Not as stated

The peel depth attachments are `RG32Float`, not `RG16Float`
(`vtkMetalPolyDataMapper.mm:8339-8340`, `:8416-8417`). Depth readback is an exact
negation, so the sub-ULP epsilon (`:2361`) is mostly harmless; the "RG16F drops
layers" scenario does not apply.

### 2.11 `ushort → uchar` conversion — Mostly not a bug

The CPU fallback performs the same `min(src, 255)` and is used only when
`ScalarNormalizationFactor == 255` (data already in 0..255)
(`vtkMetalGPUVolumeRayCastMapper.mm:3129-3143`). The 1.0 filler matches the CPU
path's 255 alpha. The only valid part is the 32-bit `uint srcIdx` (`:9525`)
potentially overflowing for extremely large volumes; `volume_transpose_xz` uses
`size_t`.

---

## 3. Metal / Apple Silicon Performance

### 3.1 Glyph `[[depth(any)]]` — Confirmed (performance)

`fragment_glyph_main`/`fragment_glyph_line_main` return `FragmentOutput` with a
depth output (`:2608`, `:2630`), and `shadeGlyphFragment` writes `out.depth`
even when `depthBias == 0` (`:2593`). No `FragmentOutputNoDepth` glyph variant is
created (`vtkMetalGlyph3DMapper.mm:620-633`), so HSR/early-Z is disabled for the
whole draw. Add a no-depth pipeline when the coincident offset is inactive.

### 3.2 Variant 9 register pressure / I-cache — Confirmed (performance)

48 `half s##_j` values stay live across `MV9_FETCH(0..47)` (`:6332-6379`) and the
macro is expanded hundreds of lines. When `fc_gradientOpacity && fc_shading`,
`computeGradientFast` runs twice per sample (`:5613`/`:5632`, `:5920`/`:5939`),
and with `fc_computeNormalFromOpacity` the `gTmp`/`cached` values are computed
(`:5616`, `:5923`) and then effectively discarded when the shading path
recomputes the density gradient, so the review's "more fetches per sample"
direction is correct (the exact 18-fetch/12-TF count is
combination-dependent). Valid occupancy/I-cache concern.

### 3.3 Global atomic contention — Confirmed (performance)

`atomic_fetch_add_explicit` at `:9174` (segment pool), `:9355`/`:9401` (empty
count). SIMD-group prefix-sum + one atomic per group is applicable; the same
`simd_sum` reduction applies to `emptyCount`.

### 3.4 `kBlueNoise64` constant array — Confirmed idea; the "bug" is wrong

Dynamic indexing into a 4 KB `constant` array (`:3470`, `:3482`) is a legitimate
perf concern; a 64x64 R8 texture with repeat/nearest is the standard fix. The
claimed `blockSize < 0.5` stretching "bug" is a deliberate stretched
block-field timing mode, not GL parity: GL samples per-pixel, and the default
`JitterBlockSize=1` path matches it.

### 3.5 Redundant matrix multiplies / unused varyings — Confirmed (performance)

- Miter computes MVP up to 4-7 times per vertex (`:1627-1628`, `:1646`, `:1664`,
  `:1686-1688`); the indexed entry computes it 4 times (`:616-618`) and also
  reads three `packed_float3` per vertex (`triPos[vertex_id * 3 + j]`).
- `PointVertexOut`/`PointShapedVertexOut` carry `tangent`, `uv`, `lut_uv`
  (`:1119-1132`, `:1228-1241`) that the point fragments do not consume.
- `tessIsBoundary` is O(n²) per polygon (`:1796-1803`); for fan triangulation
  the O(1) rule is `(c1,c2)` always boundary, `(c0,c1)` iff `i == 0`,
  `(c2,c0)` iff `i == numTriangles - 1` (`:1840-1842`).

---

## 4. Layout, Hygiene & Maintainability

### 4.1 Struct alignment — Overstated

`VolumeMapperUniforms` already has `static_assert(sizeof(...) == 1752)` plus
~26 `offsetof` asserts (`vtkMetalGPUVolumeRayCastMapper.mm:272-313`), and
`SceneUniforms` is populated by fixed offsets matching MSL layout (flags at 256,
pointSize at 260; see `vtkMetalPolyDataMapper.mm:3900-4040`). There is no current
desync. Adding asserts to remaining uniform structs is still good hygiene.

### 4.2 Secret flags in padding — Factual (hygiene)

`_padCropFlags` carries several live probes/features: jitter scale `[1]`,
noprefetch/probe `[2]`, probe z `[3]`, jitter quantization `[5]`
(`:7808-7821`, `:8318`, `:7941-7944`). Promote active features to named fields;
keep pure debug ones behind a compile-time flag.

### 4.3 Debug early returns in the march — Factual, low priority

The `b.slabInfo.w` magic-range returns (`:4584-4628`) sit in the march body but
inside the `fc_slabMode` bench branch, so they are dead-code-eliminated in normal
pipelines. Low severity.

### 4.4 `[[flat]]` — Minor/micro-opt

Integer varyings (`cellId`, `propId`, `compositeIndex`, `edgeFlags`) compile and
are effectively flat; `ePos0..2` are `float2` values that are identical across
the triangle (`:613`), so interpolation is exact. `[[flat]]` is a
strictness/micro-opt, not a correctness fix.

### 4.5 Uninitialized `out.ids` — Confirmed (hygiene)

`makeFragmentOutput`/`makeFragmentOutputNoDepth` leave `ids` unset when
`!emitIds` (`:779-800`), while `colorAttachments[1]` is configured for many
pipelines (e.g. `vtkMetalPolyDataMapper.mm:7513`, `:7631`). Initialize to
`uint4(0)` (or omit attachment 1 when IDs are disabled).

### 4.6 Dead code / unused bindings — Confirmed

`fc_quadGrad` is identical to the fallback (both six scalar fetches,
`:3912-3924`), `PeelUniforms` is only declared (`:2218`), and
`fragment_peel_init` has unused bindings (`:2316-2330`). `fragment_main_nodepth`
also declares `coinOffset` (`:810`) that it never uses; `vertex_main*` bind
several streams that lean pipelines do not consume (not exhaustively audited).
The duplicate `else if` is now located: in the composite body, the second
`else if (opa > 0.0h && maskLabel == 0.0h)` repeats the preceding shading
condition without the latch term, so it is unreachable (the latch is already
folded into `skip`). It is harmless and left in place for now. The first dedup
step is applied: `MV9_COMPOSITE` and `MV9_COMPOSITE_LOOP` now share one
block-scoped `MV9_SAMPLE(_idx, _scalar)` body (unrolled rungs paste it; the
shaded 8/16 rungs call it from the rolled loop). The scalar (non-independent)
resolve and composite stages are now `resolveSample`/`compositeSample`
helpers used by `MV9_SAMPLE`, the DOEXIT driver, the baseline
non-independent driver, and the variant-8 batch-8 consumer. The
independent-components branch and the variant-8 lean unrolled fast path
remain separate (the latter intentionally, for its continuous-fetch
scheduling). `compositeSample` takes the baseline's suppression flag, and
`resolveSample` distinguishes baseline/PROC RTT timing (before gradient
opacity) from MV9/DOEXIT timing (after).

---

## 5. Second Audit Review (Minified Shader, 2026-12-12)

This section records the review of the follow-up minified-shader audit. Line
references are to the current 8,658-line `MetalShaders.metal`; host references
name the file explicitly. The audit was strongest on raymarch edge cases and
Metal performance, but several “critical” items did not reproduce.

### 5.1 Confirmed, with corrected scope

- **`segIndexMap` null dereference (critical).** `marchVolumeUnified` reads
  `segIndexMap[0]` under `fc_segHop` at `:5379` without a null check.
  `marchSegment` (`:6961`) and `fragment_volume_rtt_main` (`:7400`) pass
  `nullptr`, while the host enables `fc_segHop` globally
  (`vtkMetalGPUVolumeRayCastMapper.mm:8290`). Guard
  `segIndexMap != nullptr && segPool != nullptr`. This matches the paused
  MM_SEG crash class; treat as P0.
- **Stale independent-component gradients (baseline only).**
  `compGradReady` is declared outside the march at `:4830` and reused at
  `:6505`. Independent-component baseline shading therefore reuses the first
  opaque sample's `compGrad`. MV9 has a per-sample local flag, so default
  variant 9 is unaffected. Reset per iteration.
- **`DisablePrefetch` overloaded as a debug probe.** The main and fullscreen
  entry points return a raw probe slice when it is set (`:7004`, `:7204`),
  while the march uses it for prefetch pacing (`:4847`). Separate the probe
  flag or remove the probe.
- **`mmWarpMin` samples an inactive block texture.** `:5493` does not require
  `useMinMaxBlocks`/`fc_mmBlocks`. Gate it.
- **Variant 8 lean fast-path guard is incomplete.** `:5953` checks only
  minmax/shading/gradop/RTT; crop, mask, blanking, rectilinear, 2D TF,
  independent components, and non-composite blend modes are not excluded.
  The lean 8-tap body also lacks per-tap `tEnd`/CTP-exit checks.
- **Variants 6/7 consumer defects.** `bs[]` prefetch ignores
  `rectilinearSamplePosition`; `batchAbort` can still enter the `useMinMax`
  skip and double-advance; `marchDone` does not break the outer `while`
  (`:6085-6238`). The env-forced variant-8 suite improved from 21 to 14
  failures after the batch-consumer dedup; the remaining failures are the
  feature gaps above (crop, rectilinear, independent components, mask,
  blanking, ghost arrays, sample distance), not new regressions.
- **Variant 9 per-tap exit behavior.** `MV9_SAMPLE` checks opacity and
  `tTerminateMax`, but not `p.tEnd` or the CTP bounds for `_idx > 0`
  (`:5189-5300`). `maxSteps` bounds the total, so this is not arbitrary
  over-march; the real gap is crossing the CTP exit face inside a batch.
  Independent components also fetch the scalar in `MV9_FETCH` and then the
  full texel in `MV9_SAMPLE`, doubling 3D traffic.
- **`setupVolumeRay` hardening.** The shader loop has no `cp < 8` clamp
  (`:4057`), though the host already caps `numPlanes` at 8
  (`vtkMetalGPUVolumeRayCastMapper.mm:7332`). The claimed divide-by-zero is
  practically unreachable: when `rayDotNormal == 0` and `stopDistance > 0`,
  `startDistance == stopDistance > 0` and the preceding both-positive return
  fires. Add the clamp defensively.
- **Math/edge guards.** Confirmed with the stated caveats:
  - miter vector is not normalized before clamping and segment connectivity is
    checked only by cell id: `:1632`, `:1687`;
  - shaped-point sphere depth denominator and `sqrt` need guards: `:1335`;
  - `applySurfaceEdges` normalizes potentially zero vectors: `:458`, `:477`;
  - Phong back-facing headlight clamp and attenuation zero-guard: `:315`
    (the parallel `viewDir` claim is GL parity per §2.6 and should not be
    changed);
  - `fragment_peel` epsilon is `1e-7` on RG32Float: `:2351`;
  - segment records truncate at 16-bit step counts: `:8128`, `:8176`;
  - grid-traversal IGN jitter adds an extra `+0.5` while blue-noise does not:
    `:7683`;
  - RTT omits the main path's `JitterScale`/camera-inside anchor handling:
    `:7415`;
  - OIT resolve floors reveal at `0.01`: `:2463`.
- **Performance observations (code-confirmed; not individually benchmarked
  in this pass).** Large geometry arrays use `constant` rather than
  `const device` (`:543` and peers); point/line depth-writing variants use
  `[[depth(any)]]` (`:247`); `marchVolumeUnified` has high structural register
  pressure (`:4414`); some vertex paths still recompute matrices (`:1489`,
  `:1584`, `:2201`); `volume_compute_minmax` uses normalized `.sample`
  (`:8305`); `simd_min` runs under divergent raymarch control (`:5513`).
  These are plausible bottlenecks by inspection, but no dedicated occupancy,
  bandwidth, or GPU-timeline A/B was run for this audit. Glyph no-depth
  variants already exist, so the “all glyphs pay” part is stale; the
  variant-8 suite A/B is the only performance-adjacent measurement recorded
  here.
- **Hygiene.** Debug slab/probe returns and `dbgMirror` remain live
  (`:4699-4740`, `:8034`); `isBlanked` is duplicated at `:5055` and `:6412`;
  DOEXIT retains compile-time-dead feature blocks; ray setup is repeated
  across entry points; `vertex_main`/indexed/glyph bind unused `clipPlanes`
  (`:543`, `:848`, `:2640`); `marchVolume` has a stale `(void)segPool`
  (`:6866`).

### 5.2 Incorrect or overstated claims

| Claim | Disposition |
| --- | --- |
| Missing `[[flat]]` on `PointVertexOut`/`LineVertexOut` is a compile error | **Incorrect.** The library compiles, and a minimal MSL fragment/vertex pair with an unqualified `uint` varying also compiles on this toolchain. `[[flat]]` is strictness/micro-opt, not a current build failure. |
| `VolumeMapperUniforms` layout is broken; only `NormalComputeUniforms` has asserts | **Incorrect.** The host has `sizeof == 1752` and ~30 `offsetof` asserts at `vtkMetalGPUVolumeRayCastMapper.mm:282-329`; the MSL struct at `:2894` and the host explicit pads agree. Do not “fix” `_padClipping`/`float3` blindly. |
| OIT resolve roles are swapped relative to McGuire-Bavoil | **Intentional.** The shader stores transmittance in `accum.a` and reads a separate reveal texture; comments and host blend state agree. Only the `0.01` floor is worth revisiting. |
| Parallel-projection Phong `viewDir`, attenuation zero, `pow(0,0)` | **GL parity.** These match `vtkOpenGLPolyDataMapper` per §2.6; changing them would diverge from VTK GL. Treat as hardening only. |
| `setupVolumeRay` divides by zero | **Practically unreachable** for the reason in §5.1; keep the clamp as hardening. |
| `fragment_peel` is broken on RG16Float | **Incorrect.** Peel attachments are RG32Float (`vtkMetalDepthPeeler.mm:95`). The epsilon concern is valid but lower severity. |
| `[[depth(any)]]` penalizes almost all geometry | **Overstated.** Base surfaces use `fragment_main_nodepth`; glyphs have no-depth variants. Point/line and coincident-offset variants still pay. |
| OIT/peel ignore `kLightingDisabled` | **Mostly false.** Triangle OIT and peel check the runtime flag; line OIT correctly uses `kSceneFlagLinesUnlit`. The real gap is missed function-constant specialization (`MAX_LIGHTS, -1`) and duplicated shading logic. |
| Default marcher passes the wrong rectilinear coordinates | **Unproven / pre-existing.** The comment at `:3623` says gradients/masks/crop/min-max intentionally use the proxy position and only the scalar lookup is remapped. `resolveSample` preserves the old baseline split (`evalPoint` for gradients/masks/2D TF, `rectEvalPoint` for the dependent texel); MV9 uses rectified `rPosC`. Needs GL evidence before changing. |
| Variant 9 marches arbitrarily past `p.tEnd` | **Overstated.** `maxSteps` bounds it; the real per-batch risk is the CTP exit face (see §1.5 and §5.1). |

### 5.3 Updated priority

1. Guard `segIndexMap`/`segPool` (P0 crash).
2. Fix baseline-independent `compGradReady` per sample.
3. Per-sample or per-tap exit checks for variant 9; gate variant 8 lean
   features; repair variant 6/7 batch abort/rectilinear handling.
4. Separate the `DisablePrefetch` probe; gate `mmWarpMin`.
5. Apply the low-risk math guards (miter, point depth, edge normalize, Phong
   backface/attenuation, grid IGN `+0.5`, RTT anchor, segment packing, OIT
   floor).
6. Performance/hygiene follow-ups from §5.1.

## Suggested Priority

> The original verification priority follows. For the second audit, see §5.3.

1. Variant 9 per-sample latch (`tTerminateMax` + `kExitAcc`) — output bug.
2. Glyph `modelPos` transform for clip planes — output bug.
3. `sampleVolumeTexel` swizzle + RG8 in `fc_gradNearest` — transposed/RG8
   correctness.
4. Two-sided specular in `computeVolumeLighting`.
5. Grid traversal non-composite blend modes (fix or reject the path).
6. Min-max state swap; remove dead `curBlockSolid`/`solidRun`.
7. Latent safety: split `buildFlags` bits, `min(segMeta.w, 16u)`, `bsI > 64`.
8. Performance: no-depth glyph pipelines, SIMD atomics, blue-noise texture,
   precomputed MVP matrices, `[[flat]]`/unused varyings.

## Coverage Checklist

Every bullet from the original reviewed analysis, mapped to its verification
section. The follow-up minified-shader audit is covered in §5.

| Review item | Section |
| --- | --- |
| 1.1 Inverted min-max block encoding | §1.1 |
| 1.2 `buildFlags` bit-2 collision / `dbgOut` writes | §1.2 |
| 1.3 Segment pool corruption when `segMeta.w > 16` | §1.3 |
| 1.4 Glyph clipping on untransformed `modelPos` | §1.4 |
| 1.5 Batch overrun past geometry/bounds (variants 8/9) | §1.5 |
| 1.6 Segment hopping misses gaps / no batch clamp | §1.6 |
| 1.7 Descending rectilinear negative UVs | §1.7 |
| 1.8 Superblock stride divide-by-zero / hardcoded 64 | §1.8 |
| 2.1 Two-sided volume specular reflection | §2.1 |
| 2.2 Double-flipped glyph backface normals / NaN | §2.2 |
| 2.3 Variant-9 blanking (mode 0, no neighbors) | §2.3 |
| 2.4 Empty-space skip coordinate mismatch + fix | §2.4 |
| 2.5 `sampleVolumeTexel` swizzle; RG8 in `fc_gradNearest` | §2.5 |
| 2.6 `viewDir` parallel, attenuation guard, `pow(0,0)`, five `w` divisions, `lineDerivativeNormal` | §2.6 |
| 2.7 Grid traversal `+0.5` and per-brick blend modes | §2.7 |
| 2.8 RTT parallel `tStart` ignores entry/clip | §2.8 |
| 2.9 `computePhongLightingVolumeFast` `vDotR` clamp | §2.9 |
| 2.10 `fragment_peel` epsilon / depth format | §2.10 |
| 2.11 `ushort→uchar`, filler 1.0, 32-bit `srcIdx` | §2.11 |
| 3.1 Glyph `[[depth(any)]]` disables early-Z/HSR | §3.1 |
| 3.2 Variant-9 register pressure + duplicated gradient fetches | §3.2 |
| 3.3 Global atomic contention + SIMD reduction | §3.3 |
| 3.4 `kBlueNoise64` array; `sampleJitterNoise` blockSize | §3.4 |
| 3.5 Redundant matrix multiplies, `triPos` reads, unused varyings, `tessIsBoundary` O(n²) | §3.5 |
| 4.1 Struct alignment / `static_assert` | §4.1 |
| 4.2 Secret flags in `_padCropFlags` | §4.2 |
| 4.3 Debug early returns on `slabInfo.w` | §4.3 |
| 4.4 Stage-in/out `[[flat]]` qualifiers | §4.4 |
| 4.5 Uninitialized `out.ids` | §4.5 |
| 4.6 Dead code, unused bindings, duplicate `else if`, dedup raymarch loops | §4.6 |

## Implementation Status

The section text above records the verified pre-fix state; its line references
predate the fixes in this branch. Current status:

Applied in this branch:

- Correctness: §1.1 (writer/reader agree; dead `curBlockSolid`/`solidRun`
  removed), §1.2 (debug mirror moved to `buildFlags` bit 2), §1.3 (`maxGaps`
  capped at 16), §1.4 (glyph `modelPos` transformed), §1.5 (per-sample MV9
  opacity/`tTerminateMax` latch), §1.7 (descending rectilinear UVs no longer
  negated), §1.8 (`bpsI >= 1` and super leaps gated to exact 64-cell tiles).
- Correctness: §2.1 (two-sided reflection uses unflipped `nDotL`), §2.2 (zero
  derivative-cross NaN guard), §2.3 (MV9 uses the center+6-neighbor blanking
  helper), §2.4 (skip distances derived from `evalStep`), §2.5
  (`sampleVolumeTexel` swizzle; `fc_gradNearest` uses the RG8-aware scalar
  helper), §2.6 (finite projective-`w` guards in the five screen-offset vertex
  paths and a zero-derivative `lineDerivativeNormal` fallback; the GL-parity
  items are unchanged), §2.7 (grid traversal limited to `COMPOSITE_BLEND`),
  §2.8 (RTT `tStart` measures from `rayOrigin` to the clipped entry), §2.9
  (fast specular skip gated to `shininess >= 10`), §2.11 (`srcIdx` widened to
  `size_t`).
- Performance: §3.1 (no-depth glyph Tri/Line pipelines), §3.2 (one shared
  scalar/density gradient between gradient opacity and shading in both MV9
  composite macros; default pipelines dead-strip the 48/32-wide rungs unless
  `fc_fragBatch` selects them), §3.5 (precomputed MVPs, unused point varyings
  removed, O(1) fan boundary test; indexed-edge corners now compute
  window positions only on the provoking vertex and read `triPos` once per
  triangle), §3.4 (the 4 KB `kBlueNoise64` constant
  array is replaced by one shared 64x64 R8Unorm texture; both the default
  per-pixel and `VTK_METAL_TEST_JITTER_BLOCKFIELD` stretched-block paths
  render).
- Hygiene: §4.1 (`offsetof` asserts for the promoted flag fields plus
  `PerBlockData`/`GridTraversalUniforms` fields), §4.2 (`_padCropFlags` slots
  promoted to named fields with unchanged offsets), §4.4 (`[[flat]]` on
  triangle-invariant varyings), §4.5 (pick IDs initialized to zero), §4.6
  (dead `fc_quadGrad`/`PeelUniforms`/unused fragment bindings removed; lean
  surface pipelines now skip the color/UV/cell-ID/scalar-coordinate vertex
  streams they compile out; `MV9_COMPOSITE` and `MV9_COMPOSITE_LOOP` now share
  one `MV9_SAMPLE` body; its scalar resolve/composite stages are shared
  `resolveSample`/`compositeSample` helpers, now also used by DOEXIT, the
  baseline non-independent path, and the variant-8 batch-8 consumer; the lean
  variant-8 fast path stays separate).

Items marked **GL parity** were intentionally left matching
`vtkOpenGLPolyDataMapper` / `vtkVolumeShaderComposer`.

## Still Not Applied

- §1.6 `fc_segHop` batch/gap re-sync (output-safe missed optimization).
- §3.2 register-diet benchmark is done (see the FRAG_BATCH measurements in the
  consumer follow-up): the default caps (dense-fine 1, lean-fine 16) are optimal;
  forcing 48 costs 2.2x on dense NIFTI and 1.25x on sparse DICOM, so the wide
  rungs must stay dead-stripped unless explicitly requested.
- §3.3 SIMD-group atomics (paused: the earlier SIMD experiment crashed under
  `VTK_METAL_TEST_MM_SEG=1` and was reverted).
- §4.2 compile-time gating of the pure-debug flag fields.
- §4.3 debug early returns (dead-code-eliminated in normal pipelines).
- §4.6 remaining dedup: the four scalar raymarch drivers now share
  `resolveSample`/`compositeSample`; the independent-components path and the
  lean variant-8 fast path remain separate. The confirmed-but-unreachable
  duplicate `else if` in the composite body is still present.
- §5.1 second-audit variant 6/7/9 consumer items: rectilinear prefetch,
  `batchAbort` double-advance, and `marchDone` early-exit are applied; the
  variant-9 exit clamp was investigated and reverted (sub-texel overshoot; see
  the consumer follow-up below).
- §5.1 performance/hygiene items: `constant` vs `const device` geometry
  bindings, point/line depth-output reduction, remaining per-vertex matrix
  multiplies, normalized min-max sampling, debug-path gating, DOEXIT dead
  branches, and unused vertex `clipPlanes` bindings. (The duplicated
  DOEXIT/baseline blanking blocks now call the shared `isBlanked` helper; the
  `simd_min` warp skip and super-level were benchmarked and kept off, and the
  fine-tier block size was retuned 16→8 — see "Min-Max Perf A/B" below.)

## Follow-up Session Status (2026-12-12)

Applied after the §5 disposition:

- §5.1 P0 crash: `marchVolumeUnified` now gates `fc_segHop` on
  `segIndexMap != nullptr && segPool != nullptr`. The host sets `fc_segHop`
  when the `VTK_METAL_TEST_MM_SEG` pre-pass is active, while
  `marchSegment`/`fragment_volume_rtt_main` always pass null pool pointers.
- §5.1 baseline independent-component gradients: `compGradReady` is reset per
  sample so later opaque steps no longer reuse the first sample's gradient.
- §5.1 `DisablePrefetch` probe separation: the slice-dump probe moved to a new
  offset-preserving `ProbeEnabled` field (`_padCropFlags` shrunk 25→24,
  `static_assert` at 540); `VTK_METAL_TEST_PROBE`/`PROBE_Z`/`PROBE_RAW` set it,
  and `DisablePrefetch` again means only prefetch pacing.
- §5.1 `mmWarpMin` gated on `useMinMaxBlocks` so it never samples an inactive
  block texture.
- §5.1 variant-8 lean path guard completed: restricted to `fc_blendMode == 0`
  and excludes crop, mask, blanking, rectilinear, 2D TF, independent
  components, and dependent RGBA/LA (matching the DOEXIT guard).
- §5.1 low-risk math/edge guards: `applySurfaceEdges` zero-length edge/normal
  fallbacks; shaped-point sphere `sqrt(max(1-d*d,0))` and perspective depth
  denominator guard; `computePhongLighting` zero `viewDir` and attenuation
  denominator guards; segment builder falls back to composite-all when
  `steps > 0xFFFF` (16-bit gap packing); grid-traversal IGN jitter drops the
  extra half-pixel so it matches the blue-noise phase; RTT now applies
  `JitterScale` and the camera-inside anchor clamp like the main path.
- Intentionally left: OIT resolve `max(reveal, 0.01)` (byte-identical to
  `vtkOrderIndependentTranslucentPassFinalFS.glsl`), `fragment_peel` `1e-7`
  epsilon (RG32Float attachments), and unnormalized miter offsets (changing
  the math would alter join geometry).

Verification: shader compiles under `xcrun -sdk macosx metal -std=metal3.0`
(only the pre-existing `currentT`/`useMinMax` warnings); `--tests` build and
the core (175/175), volume (97/97), and module (16/16) Metal suites all pass.
The same-machine `run_macos_metal_bench.sh --compare` standard profile also
passes all 12 cases with no Metal or M/GL change beyond the 10% noise gate.
The bench exercises the default composite path, not the env-gated
variant-8/MM_SEG/RTT/grid-traversal paths touched here.

## Min-Max Perf A/B (2026-12-13)

Two §5.1 items were flagged as "plausible by inspection, never benchmarked".
Both were measured directly on the DICOM study (`IMRToraceAddome`,
Y-transpose, Metal-only, 20 frames x 3 reps) and both are regressions, so they
stay off by default:

- `VTK_METAL_TEST_MM_WARPMIN` (warp-coherent `simd_min` block skip): SD0.5
  1024 `31.7 -> 34.5` (+9%) at min 2, `33.5` (+6%) at 16; SD0.5 2048
  `86.5 -> 93.8` (+8%) at 4, `95.2` (+10%) at 8. The per-sample block probe
  costs more than the coalesced leap saves on fine sparse rays.
- `VTK_METAL_TEST_MM_SUPER` (third occupancy level): SD0.5 1024
  `33.6 -> 44.5` (+32%), SD0.5 2048 `90.8 -> 119.4` (+31%).

The block-summary edge is not a regression — it was just mis-sized for the
bench profile. `VTK_METAL_TEST_MM_BLOCKSIZE` A/B on the same study, SD0.5,
showed the former fine-tier BS=16 losing to BS=8 on every view/resolution
tried: 400x400 `11.8 -> 9.9` (-17%), 1024x1024 `31.7 -> 25.8` (-19%),
1024x1024 az45 `22.3 -> 19.7` (-11%), 2048x2048 `86.7 -> 71.1` (-18%);
BS=32 regressed (+26% at 1024). BS8 and BS16 produced byte-identical output
(0 thresholded error vs GL). `VolumeMinMaxBlockSize` therefore now returns 8
for both tiers (previously 16 fine / 8 coarse).

This contradicts the landed §37.23/§37.24 fine-tier verdict in
`HARNESS_VS_APP_GAP.md` ("BS16 optimal"), so the §37.24 protocol was re-run on
current HEAD to check. Same recipe (SD0.5, `JITTER=0`, `MARCH_CAP=32`,
2048², `IMAGE_SAMPLE_DISTANCE=1.0`, MV9, `MINMAX=1 ACCEL=1`, `axz` =
`CAM_AXIS=z`, `obl` = default, ABBA `16/8/8/16`):

| view | BS16 | BS8 | BS8 Δ |
| --- | --- | --- | --- |
| `axz` | 251.88 / 251.18 | 198.17 / 198.15 | -21% |
| `obl` | 87.60 / 87.99 | 70.44 / 73.32 | -18% |

The repeats within each arm agree to <0.3%, so the ordering is not noise: on
current code BS8 wins, the opposite of §37.23/§37.24. That verdict was taken
on `1896bf38bd` (§37.14 recipe); `perf_investigation_part2.md` §22 (Sep 5)
already records that the fine-tier BS16 edge was "before cull+ladder … now …
BS wins", i.e. the later march restructuring (W1PRE/dense/rolled loops) and
MV9 work eroded it. `perf_investigation_part2.md` §22/§23 does not A/B
BS8-vs-BS16 directly; it only shows blocks-on vs off (tie for sparse Airways,
large win for dense SkinOnBlue), which this change preserves.

**Absolute-ms check (why these are ~2x the Aug tables).** Verified the run is
genuinely mv9 on this case (mv0 130.4/130.8 ms vs mv9 89.5/90.1 ms; the
`[march] variant=0` debug lines are the pre-warm permutations, not the active
pipeline). The current 89.5 ms matches the Sep 5 handoff's corrected reference
("real Airways blocks-on fine … ~96 ms at 2048", `volume_suite_handoff.md`),
so the gap to §37.23/§38.2 (`axz` 120.4, `obl` 44.6) is the pre-restructure
baseline, not a regression. It is **not** the 0.02 shading cull: DICOM's
binary 0/1 TF never enters the culled band (handoff: "DICOM is provably
unaffected").

**Current-code finding (not changed, flagged for follow-up).** On this DICOM Y
2048 SD0.5 case the minmax/accel path is net-negative: default mv9+mm+blocks
89.5 ms vs raw (`MINMAX=0 ACCEL=0`) 64.8 ms vs forced dense bypass 64.4 ms;
within mm, blocks help (no blocks 101.4 → 89.5). So the empty-space skip costs
more than it saves on this view/transpose — worth a dedicated look, but not
touched here since it may help the dense/axis cases.

`run_macos_metal_bench.sh --compare` standard profile after the change:
DICOM SD0.5 -21% to -24% Metal, VRC SD0.5 -26%, NIFTI flat, all 12 cases
PASS; volume suite 97/97.

## Variant Consumer Follow-up (2026-12-12)

Applied for the remaining §5.1 raymarch/batch items:

- **Variant 6/7/8-fallback rectilinear prefetch.** The unrolled consumer's
  `bs[]` prefetch sampled the raw proxy lattice point, so rectilinear grids
  resolved an un-rectified scalar for every tap (the body's `rectEvalPoint`
  only covered the dependent path). The prefetch now routes through
  `rectilinearSamplePosition`, matching `MV9_FETCH`.
- **Variant 6/7 `batchAbort` double-advance.** The out-of-bounds clamp branch
  advances one step and sets `batchAbort`, but the `useMinMax` block still ran
  on the moved position and could leap again. The block is now gated on
  `!batchAbort`.
- **Variant 6/7 `marchDone` early-exit.** Once the CTP/`tEnd`/`tTerminateMax`
  exit latches, `suppressAccum` makes further batches output-neutral, so the
  outer `while` now breaks immediately instead of grinding the frame-max span.
- **MV9 exit — investigated, not changed.** A per-batch exit clamp was
  prototyped (per-tap and dispatch-width forms), but measurement shows the
  concern is sub-texel: `setupVolumeRay` casts the ray against the per-block
  `[0,1]` data box in local space, which maps to the texture cube (rotations
  are applied to the ray, not to a larger proxy box), and the CTP exit sits
  only half a texel inside it. With a deliberately constructed transparent-
  shell / fine-step rotated volume, the clamp engaged on ~2 of 160,000 rays
  and changed one pixel by one level; the per-tap form additionally regressed
  fine DICOM ~22-27%. The clamp is therefore reverted as unnecessary
  complexity; the existing per-batch `tEnd`/CTP checks bound the overshoot.

- **MV9 register-diet measurement (2026-12-13).** Direct
  `vtkMetalGLVisualComparison --bench --backend metal`, 12 frames x 2 runs,
  1024^2, SD0.5, `MARCH_VARIANT=9`, default minmax/accel. Metal ms/frame:

  | FRAG_BATCH | NIFTI (dense-fine) | DICOM-y (sparse-lean) |
  | --- | --- | --- |
  | default (1 / 16) | **14.03** | **33.83** |
  | 48 | 30.79 (2.2x) | 42.35 (1.25x) |
  | 16 | 14.87 | 33.45 |
  | 8 | 14.47 | 42.88 (1.27x) |

  The default compile-time caps are optimal or tied; the 48/32 rungs hurt both
  workloads and staying dead-stripped unless `fc_fragBatch` explicitly selects
  them is correct. (The bench script strips `VTK_METAL_TEST_*`, so this ran the
  harness directly.)

- **Blanking dedup.** The DOEXIT and baseline marches carried identical inline
  center+6-neighbor blanking blocks; both now call the shared `isBlanked`
  helper (marked `always_inline`) already used by MV9.

Verification: shader compiles cleanly (only the pre-existing warnings). Default
(variant 9) volume suite is 97/97. The forced `VTK_METAL_TEST_MARCH_VARIANT=7`
and `=8` suites keep the documented feature-gap failures (crop, independent
components, mask/blanking, ghost arrays, sample distance) but no new ones, and
`TestGPURayCastMapperRectilinearGrid` now passes: with the pre-fix shader it
fails at `TIGHT_VALID 0.0537`; with the prefetch fix it drops below the 0.05
gate. The full standard Metal/GL benchmark passes all 12 cases with no
regression.

## Test-Coverage Gaps

The suites pass, but these applied fixes are not directly exercised:

- §1.4 instanced glyphs combined with clip planes.
- §1.5 variant-9 depth termination / opacity batch latch.
- §1.7 descending rectilinear grids.
- §2.4 non-identity (`volumeToTexture`) skip math.
- §2.8 parallel projection combined with clipping in the RTT path.
- §2.6 primitives crossing the camera plane and zero-derivative line fragments.
- §3.2 occupancy/FPS effect of compiling out the 48/32 MV9 rungs.
- §3.4 jitter parity is covered by the volume image suite in both default
  per-pixel and `VTK_METAL_TEST_JITTER_BLOCKFIELD` stretched-block modes; the
  latter still has the historical `CameraInsideNonUniformScaleTransform`
  near-miss (0.0593 in `Rendering/Metal/Testing/failures.txt`) because it
  changes the jitter field, not because of the texture path.
  The grid-traversal (texture 15) and MM_SEG synth (texture 7) bindings are
  compile-checked only; those paths are env-gated/paused.
- §2.9 low-shininess volume specular.
- §3.2 gradient opacity + shading + `ComputeNormalFromOpacity` combinations.
- §5.1 `fc_segHop` on RTT/fullscreen/selection/grid entry points (currently
  crashes or is env-paused).
- §5.1 baseline independent-components shading across multiple ray steps
  (`compGradReady` reset).
- §5.1 variant-8 lean path with crop/mask/blanking/rectilinear/2D TF/independent
  components/non-composite blend modes (the rectilinear consumer prefetch is
  now checked by `TestGPURayCastMapperRectilinearGrid` under
  `MARCH_VARIANT=7/8`).
- §5.1 MV9 exit overshoot is sub-texel (see the consumer follow-up); no dedicated
  case is warranted.
- §5.1 variant 6/7 `batchAbort` double-advance and `marchDone` early-exit have
  no dedicated case; both are output-neutral by construction (the early-exit is
  gated on the already-set `suppressAccum`, the double-advance was a redundant
  skip).
- §5.1 `mmWarpMin` with block min-max disabled.
- §5.1 miter hairpin/disconnected-segment joins, shaped-point large-sphere
  depth, zero-normal edge shading, Phong backface/attenuation, and OIT
  very-low-opacity resolve.
- §5.1 grid-traversal IGN-jitter phase parity with the blue-noise path.
