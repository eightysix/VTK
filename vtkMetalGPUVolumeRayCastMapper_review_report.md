# `vtkMetalGPUVolumeRayCastMapper.mm` — Review Evaluation & Remediation Plan

- **Target file:** `Rendering/Metal/vtkMetalGPUVolumeRayCastMapper.mm` (10,903 lines)
- **Report scope:** Evaluation of the submitted code review, verification of every claim against source, corrected triage, and a phased fix plan.
- **Report date:** 2026-12-13
- **Method:** Each review claim was checked by reading the referenced code paths in the source file and the renderer/queue ownership code in `vtkMetalRenderer.mm` / `vtkMetalRenderWindow.mm`. Line numbers below refer to the current tree.

---

## 1. Executive Summary

The review is **technically strong and largely accurate** — roughly **90%** of its findings were verified against the source. The high-value findings are:

- The two CPU/GPU **counter-buffer races** (`SegPoolCounterBuffer`, `MinMaxCountBuffer`).
- The **out-of-bounds negative index** in `UpdateBlankingTexture` for single-slice axes.
- The **`numTuples` vs voxel-count overruns** in the transfer-2D / Y-axis / mask uploads.
- The **`fc_fineSD` PSO cache-key collision** (`<1.5` key vs `<0.75` function constant).
- The **missing `lightUniforms` binding** in the slab ping-pong pass.
- The **coordinate-space mismatch** in spatial slab ordering.

Corrections to the original review:

1. The blanket claim that all the mutable shared textures/buffers are a **GPU read hazard is wrong** — they use the safe reallocate-and-swap pattern.
2. The real texture-path concern is the **`VolumeTexture` / `MinMaxTexture` in-place reuse**, and even there the *concrete* defect is the **missing `usage` check**; on the shared serial queue in this renderer the reuse is correctly ordered (see §6), so it is fragility, not a demonstrated race.
3. The normalization-denominator item is **intentional OpenGL parity**, not a bug (only the SNORM `32768` vs documented `32767` nit remains).
4. Severity was inflated for the threadgroup-limit and `fopen` items.

One pushback from the revised review is **confirmed**: the `[TR] ... (GPU kernel)` prints are **active by default**, because volume transpose and GPU transpose are both default-on.

---

## 2. Verification Method

- Read all functions referenced by the review end-to-end.
- Cross-checked ownership helpers `ReleaseMetalObject`, `AssignMetalObject`, `AssignRetainedMetalObject` (`:1182-1221`).
- Cross-checked the render/queue lifecycle in `vtkMetalRenderer.mm` (`:193`, `:251`, `:1360`) and `vtkMetalRenderWindow.mm` (`:72`, `:811-817`) to validate concurrency claims.
- Confirmed MRC context: the file uses explicit `-release`, `dispatch_retain/release`, and `#if !__has_feature(objc_arc)` blocks (`:10877-10889`).

Status legend: **CONFIRMED** = matches source; **CONFIRMED (severity/location adjusted)**; **WRONG/OVERSTATED**; **DEBATABLE**.

---

## 3. P0 — Memory Safety, Races, Validation (fix first)

### P0-1. `__weak` on a C++ `this` → completion-handler UAF — CONFIRMED
- **Where:** `ComputeMinMaxGPU`, `:6739-6755`; command buffer committed at `:6849`.
- **Issue:** `__weak vtkMetalGPUVolumeRayCastMapper* weakThis = this;` does not produce a zeroing weak reference for a C++ pointer under MRC. The handler captures a raw `this` and dereferences `m->MinMaxEmptyBlockFraction` at `:6749`. The min-max command buffer is committed **outside** `FrameSemaphore`, and `GPURender` can early-return (e.g. `:9139`, `:9168`, `:9172`) after that commit without committing a frame buffer. Destroying the mapper then yields a dangling `this`.
- **Nuance:** If a frame buffer is later committed on the same serial queue, in-order execution usually drains the min-max buffer first. The early-return cases are the real exposure.
- **Fix options:**
  - Track the min-max command buffer with an atomic in-flight counter drained by `WaitForInFlightFrames()`; or
  - Capture a `std::shared_ptr<std::atomic<float>>` result sink by value and store into it from the handler instead of touching `this`; or
  - Move the empty-block fraction computation onto a dedicated counter the handler writes via a captured shared state object.

### P0-2. `SegPoolCounterBuffer` CPU/GPU race + invalid `didModifyRange:` — CONFIRMED
- **Where:** allocation `:2763-2764` (`MTLResourceStorageModeShared`); CPU read/zero `:10237-10238` (RTT path) and `:10700-10708` (direct path).
- **Issue (race):** the buffer is single-buffered. After the frame-semaphore wait (`:10138`) up to **two** prior frames may still be executing and referencing `segCntBuf`. The CPU reads (`:10701`) and zeroes (`:10237`, `:10707`) it while those frames may still be writing.
- **Issue (validation):** `didModifyRange:` is only valid for `MTLResourceStorageModeManaged`; calling it on a `Shared` buffer triggers a Metal API validation assertion.
- **Fix:** ring-buffer the counter (index by `UniformFrameIndex % 3`) or drain frames before touching it; remove the `didModifyRange:` calls for shared storage (shared memory is coherent on Apple silicon).

### P0-3. `MinMaxCountBuffer` CPU `memset` race — CONFIRMED
- **Where:** `:6695-6709` (buffer created `Shared`; `memset(cntBuf.contents, 0, 4)` at `:6709`).
- **Issue:** no drain before zeroing; a previous `ComputeMinMaxGPU` command buffer may still be reading/writing it. The completion handler also reads `.contents`.
- **Fix:** ring-buffer (3 slots) or drain; alternatively zero on GPU inside the same compute pass.

### P0-4. `UpdateBlankingTexture` negative array index when an axis is 1 — CONFIRMED
- **Where:** `:5134-5140`.
- **Issue:** `kc = (k < nz - 1) ? k : nz - 2` yields `-1` when `nz == 1`; same for `jc` (`ny == 1`) and `ic` (`nx == 1`). The negative `cellId` at `:5152` reads before `src` (`:5154`).
- **Reachability:** the `else` branch is the point-data-with-cell-ghost path; for a single-slice point-data volume `cellData` is false (`:5104`) and `kc` goes negative.
- **Fix:** clamp indices, e.g. `kc = std::min<vtkIdType>(k, std::max<vtkIdType>(0, c2 - 1))` (and analogues for `j`/`i`).

### P0-5. `numTuples` vs voxel-count overruns — CONFIRMED
- **`UpdateTransfer2DTexture` (`:5597-5631`):**
  - `tf2DData` is sized `w*h*4` (`:5605`) but `ConvertVolumeData` is passed unclamped `numTuples` (`:5608-5609`); `numTuples > w*h` writes past the vector.
  - Source component count is hard-coded to `4` (`:5608`) although the array is accepted with `GetNumberOfComponents() >= 4` (`:5590`), so ≥5-component data is read with the wrong stride.
- **`UpdateTransfer2DYAxisTexture` (`:5711-5749`):** staging `yData` sized `numTuples` (`:5718-5719`) but `replaceRegion:` requests `dims[0]*dims[1]*dims[2]` (`:5743-5749`) → over-read when `numTuples < voxelCount`.
- **`UpdateMaskTexture` (`:5803-5915`):** same pattern — staging sized `numTuples` (`:5816`, `:5835`, `:5854`) while `replaceRegion:` spans the full `dims` (`:5907-5915`).
- **Fix:** clamp `numTuples = min(numTuples, dims[0]*dims[1]*dims[2])`; pass the real source component count; size staging from the voxel count, not the reported tuple count.

### P0-6. `GetColorImage` leaks the full readback buffer — CONFIRMED
- **Where:** `:3922` `void* tmp = malloc(...)`; never freed before scope exit at `:3944`. Contrast `GetDepthImage`, which calls `free(tmp)` at `:4022`.
- **Impact:** one leak of `w*h*4` bytes per readback (WindowToImageFilter / RenderToImage workflows).
- **Fix:** use `std::vector<uint8_t>` / `std::vector<float>` in both methods, or add `free(tmp)`.

---

## 4. P1 — Rendering Correctness & Real Leaks

### P1-1. PSO cache-key mismatches — CONFIRMED
- **`fc_fineSD`:** key bit uses `SampleDistance < 1.5f` (`:8092`); function constant uses `< 0.75f` (`:8316`). SD `1.0` and `0.5` share a key but need different constants → wrong PSO returned.
- **`fc_segHop`:** constant set for every `hasFeatureConstants` pipeline (`:8295-8299`) but the key bit is only added for `RenderToImage`/`RayAtlas`/`OffscreenLayer` (`:8085-8090`); other types can collide across segment-resource init/purge.
- **`fc_gradFloat`:** set from `VTK_METAL_TEST_GRAD_FLOAT` (`:8312-8313`) with **no** key bit → toggling env mid-process returns a stale PSO.
- **Fix:** make every function constant derive from the key (use identical predicates), or add explicit bits for `gradFloat` and a general `segHop`.

### P1-2. Missing `lightUniforms` binding in slab ping-pong — CONFIRMED
- **Where:** slab loop `:10623-10659`; new encoder `slabEnc` at `:10643`; `BindEncoderResources` at `:10653` (binds buffers 1/5/6/7 and textures, **not** fragment buffer 4); `DrawBlocks` at `:10656`.
- **Contrast:** direct single-pass path binds it at `:10509`; RTT path at `:10359`; grid path at `:10443`.
- **Issue:** shaded multi-slab rendering reads an unbound fragment buffer 4.
- **Fix:** add `[slabEnc setFragmentBytes:&lightUniforms length:sizeof(lightUniforms) atIndex:4];` (and keep it in sync if the loop adds more buffers).

### P1-3. `raysAscending` normalized vs physical coordinate mismatch — CONFIRMED
- **Where:** `:10613-10620`.
- **Issue:** `CameraVolumePos` is normalized `[0,1]` (`NormalizeToVolumeSpace`, `:1832-1835`, used at `:9321-9323`), while `VolumeBoundsMin/Max` are physical model coords (`:9307-9315`). Comparing against `0.5f*(Min+Max)` is dimensionally wrong.
- **Fix:** compare `CameraVolumePos[slabAxis] < 0.5f`.

### P1-4. `VolumeTexture` reuse ignores `usage` — CONFIRMED (reclassified from "race")
- **Where:** reuse conditionals `:3212-3218` and `:4738-4744` check width/height/depth/pixelFormat only; the `usage` flags are set at creation (`:3230-3231`, `:4756-4757`).
- **Issue:** reusing a `ShaderRead`-only texture when a later GPU-transpose upload needs `ShaderRead|ShaderWrite` yields a texture the compute kernel cannot write.
- **Queue-ordering note:** on the renderer's shared **serial** queue, in-place rewrite is correctly ordered — frame command buffer is created on the same queue (`vtkMetalRenderer.mm:251`) and committed at `:1360`, after `GPURender`; there is no `enqueue`. So this is **fragility + the usage bug**, not a demonstrated data race. Reallocating or draining is still the safer pattern.
- **Fix:** include `usage` (and storage mode) in the reuse predicate; reallocate on mismatch.

### P1-5. `SegDummyBuffer` double-retain and missing cleanup — CONFIRMED
- **Where:** `:8564-8568` uses `AssignRetainedMetalObject` on the `+1` from `newBufferWithLength:` (so `+2`), and the object is never released (explicitly skipped at `:3718-3719`, absent from `ReleaseGraphicsResources` `:3768-3861`).
- **Fix:** use `AssignMetalObject`, and release `SegDummyBuffer` in `ReleaseGraphicsResources`.

### P1-6. Compute pipelines omitted from `ReleaseGraphicsResources` — CONFIRMED
- **Where:** `SuperReduceComputePipeline` (created `:6331`) and `TransposeComputePipeline` (created `:3273`, `:4799`) are not released in `:3768-3861`.
- **Fix:** add `ReleaseMetalObject` for both.

### P1-7. `EnsureImageSampleResources` PSO cache overwrite leak — CONFIRMED
- **Where:** `:2564` `this->PipelineCache[k] = (__bridge void*)pso;` overwrites an existing keyed entry without releasing the prior `+1`. The key is dimension-independent (`:2562-2563`), so resizes re-enter with the same key.
- **Fix:** release the previous entry before overwrite (or reuse a single-slot member without caching).

### P1-8. Shared `MaskUpdateTime` drops label-map TF updates — CONFIRMED
- **Where:** `UpdateMaskTexture` bumps `MaskUpdateTime` (`:5917`); `UpdateLabelMapTransferTexture` tests and bumps the same timestamp (`:5970`, `:6076`). `GPURender` calls mask first (`:9161`) then label-map (`:9164`), so a same-frame label TF change is skipped.
- **Fix:** give the label-map transfer texture its own `vtkTimeStamp` (`LabelMapTransferUpdateTime`).

### P1-9. `doCompReload` omits `sampleDistChanged` — CONFIRMED
- **Where:** `:5358-5359`. Component 0 rebuilds on sample-distance change (`sampleDistChanged` in `doReload`, `:5264`), but components `1..3` do not.
- **Fix:** add `|| sampleDistChanged` to `doCompReload`.

### P1-10. Slab/segment aliasing of `ImageSampleColorTexture` leaves stale `ImageSamplePixelFormat` — CONFIRMED
- **Where:** `:10663-10665` (slab) and `:10854-10856` (segment) assign `BGRA8Unorm`/`RGBA16Float` textures to `ImageSampleColorTexture` without setting `ImageSamplePixelFormat`. `EnsureImageSampleResources` (`:2488-2489`) then may treat a BGRA8 alias as a valid RGBA16Float target.
- **Fix:** set `ImageSamplePixelFormat` to the alias format (or reset/flag it) when aliasing.

### P1-11. Incomplete `EnsureMinMaxComputePipelines` early return — CONFIRMED
- **Where:** `:6211-6214` returns true if only `MinMaxComputePipeline && DilateComputePipeline`. `BlockReduceComputePipeline`, `MipBlockReduceComputePipeline`, `SuperReduceComputePipeline` are ignored; a partial failure leaves them null while subsequent calls return true.
- **Fix:** require all pipelines that the current configuration needs (or track an "all created" flag).

### P1-12. Stale `SegBuildComputePipeline` on transpose-axis change — CONFIRMED
- **Where:** early-return at `:2723-2727` ignores `VolumeTextureAxisDepth`. The pipeline bakes `fc_volTransposed`/`fc_volTransposedY` at `:2817-2825`.
- **Fix:** include the baked axis in the cache-validity check or invalidate on axis change.

### P1-13. Multi-component range checks inspect component 0 only — CONFIRMED
- **Where:** `ChooseVolumeFormat` uses `scalarRange` only (`:1055`, `:1105-1149`), and `useHalf = HalfRangeIsSafe(scalarRange[0], scalarRange[1])` (`:1061-1062`).
- **Issue:** for multi-component volumes, components `1..3` may exceed `255` (USHORT→R8 narrowing) or `65504` (half range) and are silently clamped/overflowed.
- **Fix:** compute union min/max across all components (or per-component format), or disable narrowing/half when any component exceeds the bound.

### P1-14. Normalization denominators — DEBATABLE (mostly intentional)
- **Where:** `GPURender` uses `glDenom = normFactor + 1.0f` for `255`/`65535` (`:9456-9466`); other sites divide by `normFactor` (`ScalarMinCompHalf` `:9503-9504`, `ComputeMinMaxGPU` `:6566`, `MakeNormalComputeUniforms` `:1715-1724`, `GradientOpacityMax` `:9702-9703`).
- **Finding:** the `+1` is **intentional OpenGL `GetScaleAndBias` parity** (see comment `:9450-9455`). Remaining genuine nit: `VTK_SHORT` uses `NormalizationFactor = 32768.0f` (`:1142`) while the comment/sNorm mapping says `/32767` (`:1135`).
- **Action:** confirm intent for `ScalarMinCompHalf`/`ComputeMinMaxGPU` divergence; fix or document the SNORM `32768`/`32767` split.

### P1-15. Minor logic errors — CONFIRMED
- **`SetMaskUniforms` dead precompute** (`:6124-6156` computes scale/bias per data type, including `arr->GetRange`), then both are overwritten unconditionally from `maskTex.pixelFormat` (`:6167-6186`). Remove the dead branch or make it authoritative.
- **Clipping-plane warning** `GetNumberOfItems() >= 8` (`:7332`) — should be `> 8` (all 8 planes are consumed; loop caps at 8 at `:7254`).
- **`EnsureEffectiveInput`** never sets `this->EffectiveInputSource = dataSet` in the `img && !CellFlag` fast path (`:4052-4070`), so the reuse check at `:4059` never hits for point-data image inputs. Set the source (also cheap and harmless).

---

## 5. P2 — Hygiene, Defensive, Performance

### P2-1. MRC descriptor / partial-allocation leaks
- `EnsureShaderLibrary` `MTLCompileOptions` leaked (`:2382`).
- `EnsureSegResources` `segFc` leaked (`:2815`); partial allocs leak when a combined null check fails before assignment (`:2751`, `:2771`).
- `EnsureSlabResources` leaks `texA`/`texB` if the other fails (`:2617-2621`).
- `UpdateVolumeTexture` misses `[stagingBuf release]` on `!tex` (`:4761-4765`); it is present in `CreateGlobalVolumeTexture` (`:3237`).

### P2-2. Pre-warm compiles wrong variants
- `UpdateVolumeTexture` pre-warms (`:4949-4996`) before `ComputeMinMaxGPU` creates `MinMaxBlockTexture` (`:6685`) and before `DepthKeyActive`/`CameraKeyActive` are set (`:9337`, `:9858`). The block/super/depth/camera key bits are therefore wrong at warm time, causing misses.
- **Fix:** move pre-warm after the per-frame key state is established, or warm with the final `featureMask`.

### P2-3. Default-on / hot-path logging — CONFIRMED (original review correct)
- Unconditional `[march] fc_doExit=...` at `GetOrCreateVolumePipeline` `:8361`.
- `[TR] ... (GPU kernel)` at `CreateGlobalVolumeTexture` `:3070` and `UpdateVolumeTexture` `:4563` fire **by default** because `VolumeTransposedActive()` (`:466-468`) and `VolumeTransposeGPU()` (`:540-542`) both default to true, for 1-component `uchar` volumes with Z not shortest (`:511-527`).
- `[RG8]` (`:3125`, `:4655`) is gated by default-off `VolumeRg8PairActive()` (`:443-451`).
- `[TRBENCH]`/`[TR_DUMP]` are env-gated.
- **Fix:** guard the default-on `[TR]`/`[march]` prints behind a debug env; cache `getenv` results once.

### P2-4. Defensive clamps
- `maxTotalThreadsPerThreadgroup` assumed 1024 in `EncodeNormalCompute` (`:1756-1763`); 8×8×8 (512) hard-coded in conversion/minmax dispatches (`:2985-2987`, `:4480-4482`). Transpose already clamps against `[pso maxTotalThreadsPerThreadgroup]` (`:4803-4804`). Low probability on Apple GPUs; still worth clamping for robustness.

### P2-5. Unchecked debug `fopen` / `GetVoidPointer(0)`
- `fopen("/tmp/app_uniforms.bin")` etc. at `:10161-10171`; `app_verts.bin`/`app_idxs.bin` at `:7672-7677` — no null checks.
- `scalars->GetVoidPointer(0)` assumed non-null in `UpdateVolumeTexture` (`:4433`, `:4469`, `:4675`, `:4731`), `UpdateMaskTexture` (`:5817`), `UpdateTransfer2DTexture` (`:5608`), `UpdateMinMaxTexture` (`:7014`); `ComputeDenseBypass` guards. SOA/implicit arrays can return null.
- **Fix:** null-check (debug-only paths can early-return) and guard `GetVoidPointer`.

### P2-6. Dead / redundant code
- `ComputeMaxChordMM` duplicates `maxChordMM = std::min(maxChordMM, diagMM)` (`:734`, `:736`).
- `ComputeMinMaxGPU` declares unused `int bsZ` (`:6901`).
- `IsCameraInside` called up to 3×/frame (`:7514`, `:9337`, `:10192`).
- `ComputeVolumeBounds` recomputed in `UpdateVolumeTexture` (`:4369`) and `SetupBuffers` (`:7504`).
- `ResolveNumSlabs` called twice in one ternary (`:8856-8857`).

### P2-7. Maintainability / duplication
- `CreateGlobalVolumeTexture` and the reload branch of `UpdateVolumeTexture` duplicate ~150 lines and have already diverged (component checks, cleanup).
- RayAtlas render pass + `SegBuildComputePipeline` dispatch duplicated between RTT (`:10244-10328`) and direct (`:10714-10810`).
- `SetupBuffers` duplicates box construction / polydata extraction across its two branches (`:7544-7694`, `:7695-7910`).
- `DrawBlocksFullscreen` (`:8784-8862`) and `GPURender` (`:9900-9965`) duplicate `featureMask` assembly.

---

## 6. Corrections & Refinements (Review vs Source)

| Review claim | Verdict | Notes |
| --- | --- | --- |
| All mutable shared textures/buffers are GPU read hazards | **WRONG** | They reallocate then fill (`:5306-5325`, `:5525-5544`, `:5889-5915`, `:7647-7690`); Metal retains old resources for in-flight buffer. Safe swap. |
| `VolumeTexture`/`MinMaxTexture` in-place reuse is the real hazard | **CONFIRMED but reclassified** | Real defect is the missing `usage` check; in-place rewrite is correctly ordered on the shared serial queue (see below), so fragility not a demonstrated race. |
| Normalization `+1` is a bug | **DEBATABLE → intentional** | OpenGL parity per comment `:9450-9455`; only SNORM `32768`/`32767` nit remains. |
| Severity of threadgroup limits / `fopen` | **INFLATED** | Debug-only / low-probability on Apple silicon; keep as P2. |
| `[TR]` prints are env-gated | **WRONG (revised review is right)** | Transpose + GPU transpose default-on (`:466-468`, `:540-542`); `[TR]` at `:3070`/`:4563` fires by default. |

**Queue-ordering detail (added during verification):**
- The frame command buffer is created on the same `GetMetalQueue()` (`vtkMetalRenderer.mm:251`) and committed at `:1360`, after `GPURender`; there is no `-[MTLCommandBuffer enqueue]`.
- Commit order on the serial queue is therefore `frame N-1 → uploadCmdBuf (inside GPURender) → frame N`, which correctly orders prior-frame reads before an in-place write. Realloc/drain is still recommended for robustness.

---

## 7. Corrected Triage

| Priority | Items |
| --- | --- |
| **P0 — Safety / Races / Validation** | P0-1 `__weak` C++ `this` UAF; P0-2 `SegPoolCounterBuffer` race + `didModifyRange:` on `Shared`; P0-3 `MinMaxCountBuffer` memset race; P0-4 `UpdateBlankingTexture` negative index; P0-5 `numTuples`/dims overruns (Transfer2D + hardcoded 4 comps, YAxis, Mask); P0-6 `GetColorImage` malloc leak. |
| **P1 — Correctness / Real Leaks** | P1-1 `fc_fineSD`/`fc_segHop`/`fc_gradFloat` key mismatches; P1-2 slab `lightUniforms`; P1-3 `raysAscending` space mismatch; P1-4 `VolumeTexture` usage check (+ defensive realloc); P1-5 `SegDummyBuffer` double-retain; P1-6 unreleased `SuperReduce`/`Transpose` pipelines; P1-7 `EnsureImageSampleResources` cache leak; P1-8 `MaskUpdateTime` aliasing; P1-9 `doCompReload` sample-distance; P1-10 `ImageSamplePixelFormat` aliasing; P1-11 `EnsureMinMaxComputePipelines` guard; P1-12 stale `SegBuildComputePipeline`; P1-13 component-0-only ranges; P1-15 minor logic errors. |
| **P2 — Hygiene / Defensive / Perf** | P2-1 descriptor/partial MRC leaks; P2-2 pre-warm ordering; P2-3 default-on logging + `getenv`; P2-4 threadgroup clamping; P2-5 `fopen`/`GetVoidPointer` guards; P2-6 dead/redundant code; P2-7 duplication. P1-14 normalization checks live here as a minor verification task. |

---

## 8. Remediation Plan

### Phase 0 — Safety hotfixes (P0)
1. Replace `__weak` capture in `ComputeMinMaxGPU` with a lifetime-safe sink or in-flight tracking drained by `WaitForInFlightFrames()`. **Accept:** no raw `this` in any completion handler.
2. Ring-buffer `SegPoolCounterBuffer` and `MinMaxCountBuffer` (3 slots, `UniformFrameIndex % 3`) **or** drain before CPU access; remove `didModifyRange:` on shared buffers. **Accept:** no CPU read/write of a buffer a live frame may reference; no Metal validation asserts.
3. Clamp blanking indices for the `n == 1` axis. **Accept:** single-slice/nx=1/ny=1 ghost-array cases run clean under ASan/guard pages.
4. Clamp `numTuples` to voxel count in the three uploads; pass real source component count. **Accept:** over-provisioned arrays don't overrun; 5-component 2D-TF reads correctly.
5. Convert `GetColorImage` readback to `std::vector` (matching `GetDepthImage`). **Accept:** no per-readback leak under Instruments/leaks.

### Phase 1 — Rendering correctness & leaks (P1)
6. Unify PSO key/function-constant predicates (`fineSD`, `segHop`, `gradFloat`); add regression test toggling SD `1.0↔0.5` and env toggles mid-process. **Accept:** no stale-PSO artifacts.
7. Bind `lightUniforms` at fragment buffer 4 in the slab loop.
8. Fix `raysAscending` to compare against `0.5f`.
9. Add `usage`/storage to the `VolumeTexture` reuse predicate; prefer realloc on mismatch.
10. Fix `SegDummyBuffer` ownership and add missing `ReleaseGraphicsResources` entries; fix `EnsureImageSampleResources` cache overwrite.
11. Separate label-map timestamp; add `sampleDistChanged` to `doCompReload`.
12. Set `ImageSamplePixelFormat` when aliasing; extend the `EnsureMinMaxComputePipelines` guard; invalidate `SegBuildComputePipeline` on axis change.
13. Compute component-union range in `ChooseVolumeFormat` (or gate narrowing/half).
14. Fix the minor logic errors (mask precompute, clipping `> 8`, `EffectiveInputSource`).

### Phase 2 — Hygiene / performance (P2)
15. Fix MRC leaks (`options`, `segFc`, partial allocs, `stagingBuf`).
16. Reorder pre-warm after key state is final (or pass final mask).
17. Gate default-on `[TR]`/`[march]` logging; cache `getenv` flags; null-check `fopen` debug dumps; guard `GetVoidPointer`.
18. Clamp compute threadgroups against `[pso maxTotalThreadsPerThreadgroup]`.
19. Remove dead code and deduplicate the upload/seg/box/mask assembly.

### Verification gates
- Build: `./macos_metal_build.sh --resume --tests`.
- Tests: `./run_macos_metal_tests.sh` (core/volume/module suites).
- Bench: `./run_macos_metal_bench.sh --save` before shader/timing changes; `--compare` after (Metal-only gate with `--metal-only`).
- Run under Metal API validation + ASan for Phase 0/1 acceptance.

---

## 9. Appendix — Claim Checklist

| # | Claim | Status |
| --- | --- | --- |
| 1 | `__weak` C++ pointer UAF in `ComputeMinMaxGPU` | CONFIRMED |
| 2 | `SegPoolCounterBuffer` CPU/GPU race | CONFIRMED |
| 3 | `MinMaxCountBuffer` memset race | CONFIRMED |
| 4 | `didModifyRange:` on `Shared` buffer | CONFIRMED |
| 5 | Mutable textures/buffers GPU read hazard | WRONG (safe swap) |
| 6 | `UpdateBlankingTexture` negative index | CONFIRMED |
| 7 | `numTuples`/dims overruns (3 uploads) + hardcoded 4 | CONFIRMED |
| 8 | `maxTotalThreadsPerThreadgroup` assumptions | CONFIRMED (P2 severity) |
| 9 | Unchecked `fopen` / `GetVoidPointer` | CONFIRMED (P2 paths) |
| 10 | `GetColorImage` malloc leak | CONFIRMED |
| 11 | `SegDummyBuffer` double-retain + missing release | CONFIRMED |
| 12 | `SuperReduce`/`Transpose`/`SegDummy` not released | CONFIRMED |
| 13 | Descriptor / partial-allocation leaks | CONFIRMED |
| 14 | `EnsureImageSampleResources` PSO cache leak | CONFIRMED |
| 15 | Missing slab `lightUniforms` | CONFIRMED |
| 16 | `raysAscending` normalized vs physical | CONFIRMED |
| 17 | `fc_fineSD`/`fc_segHop`/`fc_gradFloat` keys | CONFIRMED |
| 18 | Pre-warm wrong variants | CONFIRMED |
| 19 | Shared `MaskUpdateTime` | CONFIRMED |
| 20 | `doCompReload` missing sample distance | CONFIRMED |
| 21 | Texture reuse ignores `usage` | CONFIRMED |
| 22 | `ImageSamplePixelFormat` aliasing | CONFIRMED |
| 23 | `EnsureMinMaxComputePipelines` guard | CONFIRMED |
| 24 | Stale `SegBuildComputePipeline` | CONFIRMED |
| 25 | Component-0-only range checks | CONFIRMED |
| 26 | Normalization denominators | DEBATABLE (intentional parity) |
| 27 | `SetMaskUniforms` dead precompute | CONFIRMED |
| 28 | Clipping warning `>= 8` | CONFIRMED |
| 29 | `EnsureEffectiveInput` missing source | CONFIRMED |
| 30 | Unconditional logging / hot `getenv` | CONFIRMED (`[march]` + default-on `[TR]`) |
| 31 | Code duplication | CONFIRMED |
| 32 | Redundant per-frame work | CONFIRMED |
| 33 | Dead/redundant code | CONFIRMED |

---

## 10. Remediation Status

**Last updated:** 2026-12-13 · **Phase 0 complete** (commit `228cd63abd`);
**Phase 1 complete** (commit `7040696cb5`).

| Item | Fix applied | State |
| --- | --- | --- |
| P0-1 | `ComputeMinMaxGPU` completion handler captures a `std::shared_ptr<std::atomic<float>>` sink; no raw/`__weak` C++ `this` remains in a completion handler. | Done |
| P0-2 | `SegPoolCounterBuffer` is three 256-byte-aligned slots indexed by `UniformFrameIndex % 3`; CPU zero/read targets the current slot; `didModifyRange:` removed on `Shared` storage. | Done |
| P0-3 | Counter zeroed on-GPU with a `fillBuffer` blit in the same min-max command buffer; CPU `memset` removed. | Done |
| P0-4 | Blanking indices clamp against cell extents (`c0/c1/c2`), so `n == 1` axes map to cell 0 instead of `-1`. | Done |
| P0-5 | 2D-TF clamps tuples to `w*h` and uses the real source component count; Y-axis and mask staging sized from the voxel count, tuples clamped, buffers zero-filled. | Done |
| P0-6 | `GetColorImage` readback uses `std::vector` instead of `malloc` (per-call leak fixed). | Done |

**Verification**

- Build: `./macos_metal_build.sh --resume` — success.
- Tests: volume **97/97**, core **175/175**, module **16/16**.
- Bench (`standard` profile): two post-change runs against the pre-change
  baseline both reported `PASS` (no Metal/ratio regression beyond the
  noise-aware 10% gate). Largest baseline delta was `nifti-1024-sd4` at
  −13.2% (faster). Only notable run-to-run swing was the known fixed-cost
  `vrc-1024-sd05` case (1.68 → 1.32 ms).
- P0-2/P0-3 live in the opt-in `MM_SEG` / `MM_BLOCKS` paths; their counter
  logic was verified by build + source review, not by the default suites.

### Phase 1 — Correctness & leaks (commit `7040696cb5`)

| Item | Fix applied | State |
| --- | --- | --- |
| P1-1 | Key/function-constant predicates unified: `fc_fineSD` uses `<0.75`, `fc_gradFloat` gained key bit 256, and `fc_segHop` shares one RTT-scoped predicate with its key bit. | Done |
| P1-2 | Slab ping-pong pass now binds `lightUniforms` at fragment buffer 4. | Done |
| P1-3 | `raysAscending` compares normalized `CameraVolumePos[axis] < 0.5f`. | Done |
| P1-4 | `VolumeTexture` reuse predicate includes required usage bits and storage mode. | Done |
| P1-5 | `SegDummyBuffer` uses `AssignMetalObject` and is released at teardown. | Done |
| P1-6 | `SuperReduceComputePipeline` and `TransposeComputePipeline` released in `ReleaseGraphicsResources`. | Done |
| P1-7 | `EnsureImageSampleResources` releases the overwritten ImageSampleBlit cache entry. | Done |
| P1-8 | Label-map TF uploads use `LabelMapTransferUpdateTime` instead of `MaskUpdateTime`. | Done |
| P1-9 | `doCompReload` includes `sampleDistChanged`. | Done |
| P1-10 | Slab/segment `ImageSampleColorTexture` aliases record their pixel format. | Done |
| P1-11 | `EnsureMinMaxComputePipelines` requires all five pipelines before early return. | Done |
| P1-12 | `SegBuildComputePipeline` tracks and invalidates on transpose-axis/RG8 change. | Done |
| P1-13 | Format selection uses the union of component ranges (half + USHORT narrowing). | Done |
| P1-14 | SNORM `NormalizationFactor` corrected to `32767` (OpenGL parity). | Done |
| P1-15 | Dead mask scale/bias precompute removed; clipping warning uses `> 8`; `EffectiveInputSource` set on the image fast path. | Done |

**Verification**

- Build: `./macos_metal_build.sh --resume` — success.
- Tests: volume **97/97**, core **175/175**, module **16/16**.
- Bench (`standard` profile): post-Phase-1 run against the pre-change baseline
  reported `PASS` (no Metal/ratio regression beyond the noise-aware 10% gate);
  `nifti-1024-sd4` remained the largest improvement at −16.6%.

**Pending:** Phase 2 (P2-1 … P2-7). P1-14 is now closed (`32767` matches the
OpenGL CPU normalization).

### Phase 2 — Hygiene (commits `05f689df46`, `dab21aef59`, `24424a34fe`, `de9252c3d5`, `96deb41388`, `c119c60d9a`)

| Item | Fix applied | State |
| --- | --- | --- |
| P2-1 | Released `MTLCompileOptions` and `segFc`; released failed slab/segment partial allocations and the staging buffer on the volume-texture creation failure path. | Done |
| P2-2 | Pre-warm extracted to `PreWarmVolumePipelines` and invoked at the end of `GPURender`, after min-max/depth/camera/segment/slab key state is final. | Done |
| P2-3 | Default-on `[TR]` GPU-transpose and `[march] fc_doExit` prints are now behind their debug envs. | Done |
| P2-4 | Normal-compute, conversion, and segment-builder dispatches clamp against `[pso maxTotalThreadsPerThreadgroup]`. | Done |
| P2-5 | Debug `fopen` dumps null-checked; volume/2D-TF/Y-axis/mask/min-max `GetVoidPointer` results guarded. | Done |
| P2-6 | Removed the duplicate max-chord clamp, an unused `bsZ`, and a duplicated `ResolveNumSlabs` call. | Done |
| P2-7 | Feature-mask assembly (`BuildVolumeFeatureMask`), the segment-builder pass (`EncodeSegmentBuilder`), the ray-atlas pass (`EncodeRayAtlasPass`), proxy-box construction (`BuildVolumeBoundsBoxPolyData`), and proxy vertex/index upload (`UploadProxyGeometryFromPolyData`) deduplicated. The CreateGlobal/Update volume upload bodies remain duplicated. | Partial |

**Phase 2 verification:** build success; tests volume **97/97**, core
**175/175**, module **16/16**; bench `standard` profile reported `PASS` with
all twelve cases passing (largest Metal delta `dicom-auto-1024-sd4` +5.2%,
largest ratio delta `dicom-y-2048-sd4` −21.9%).
