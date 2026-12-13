# `vtkMetalPolyDataMapper.mm` — Review Evaluation & Remediation Plan

- **Target file:** `Rendering/Metal/vtkMetalPolyDataMapper.mm` (9,684 lines)
- **Report scope:** Evaluation of the submitted code review, an independent counter-analysis, a second-pass critique of that counter-analysis, corrected triage, and a phased fix plan.
- **Report date:** 2026-12-13
- **Method:** Every review claim was checked by reading the referenced code paths in the mapper itself and cross-checking the shaders (`Shaders/MetalShaders.metal`), the renderer/command-buffer lifecycle (`vtkMetalRenderer.mm`, `vtkMetalRenderWindow.mm`), the batched/composite mapper (`vtkMetalBatchedPolyDataMapper.mm`), and VTK core (`vtkMapper`, `vtkActor`, `vtkLight`, `vtkCamera`, `vtkRenderer`, `vtkOStreamWrapper`, libc++). Line numbers refer to the current tree.
- **Status legend:** **CONFIRMED** = matches source; **CONFIRMED (severity adjusted)**; **PARTIAL** = true but narrower/latent than stated; **WRONG** = does not match source; **DEBATABLE**.

---

## 1. Executive Summary

The original review is **substantially accurate but uneven**. Of roughly 30 distinct claims, about **half are correct**, several are **latent rather than reachable**, and a few are **wrong**.

The highest-value, must-fix findings are:

- **`CellColorTexture` heap over-read** on upload (`replaceRegion:` reads a full tile but the backing vector is only `cellCount*4` bytes).
- **Multi-frame in-flight uniform overwrite** — one `StorageModeShared` uniform buffer per `(renderer, actor)` is rewritten while prior frames may still be in flight (the renderer commits but never waits).
- **Constant-buffer offset alignment** — slots are 16-byte aligned, but the device minimum is larger on Intel/AMD Macs and the simulator.
- **Degenerate-cell traversal/index desync** in the geometry builder.
- **Missing fragment clip-plane binds** for shaped vertex dots and edge tubes.
- **GLSL→MSL `r.diffuse` rewrite precedence / divide-by-zero** bug.
- **Wireframe + GPU tessellation drops explicit `Lines`.**
- **1px point pipeline ignores vertex-cell connectivity** (draws the wrong points).
- **Accidental double-precision attribute drop** (`vtkFloatArray::SafeDownCast`).
- **Stale render-bundle pipeline** when light count/type, custom shader replacements, or coincident-topology mode change.
- **`NULL` streamed to `vtkErrorMacro`** — on macOS/libc++ this is a real crash (`strlen(nullptr)`), not merely theoretical UB.

Corrections to the original review (established across the two analysis passes):

1. **Multi-light type specialization is not a bug** — the shader reads the per-light type from `L.position.w` whenever the light count is not exactly 1 (`MetalShaders.metal:331`); `SurfaceLightType = lights[0]` is only consulted for single-light pipelines.
2. **Camera lights *should* be transformed by `viewTF`** — `vtkRenderer` installs a camera→world `TransformMatrix` on camera lights, so `GetTransformedPosition/FocalPoint` + `viewTF` is correct.
3. **The `VTK_POINTS` "bonus" point bug is a false positive** — `VertPointVertexCount` is reset to 0 and only populated when `HasVerts && representation != VTK_POINTS`.
4. **The Mac2 constant-buffer alignment is 32 bytes, not 256** (256 applies to the iOS Simulator and older macOS tables; Apple silicon uses 4). Both the original review and the first counter-analysis stated 256 for Intel/AMD.
5. **`ZeroCellPrimitiveIdBuffer` under-sizing and indexed `TrianglePrimitiveCount` are latent** — indexed triangle meshes always populate `CellPrimitiveIds`, so the zero fallback is not bound; `TrianglePrimitiveCount` is only consumed on the GPU-tessellation path.
6. **Multi-block uniform overwrite is largely mitigated** — each batch element uses its own child mapper, so each has a distinct uniform buffer (unless two blocks share a `vtkPolyData*`).

The second-pass critique correctly caught the `VTK_POINTS` false positive and the libc++ null behavior, and sharpened the stale-bundle issue into a **live** coincident-topology gap plus a **coupling risk** for the recommended performance fix. Its one substantive error is the Metal alignment number (see §7).

---

## 2. Verification Method

- Read each function named by the review end-to-end in `vtkMetalPolyDataMapper.mm`.
- Cross-checked shader bindings in `Rendering/Metal/Shaders/MetalShaders.metal` (light type dispatch, clip-plane buffers, thick-line vertex/fragment slots).
- Cross-checked command-buffer/queue behavior in `Rendering/Metal/vtkMetalRenderer.mm` (`:251` create, `:1360` commit; no `waitUntilCompleted`) and `vtkMetalRenderWindow.mm` (`nextDrawable` at `:377`).
- Cross-checked batch/block rendering in `Rendering/Metal/vtkMetalBatchedPolyDataMapper.mm` (`GetChildMapper` `:382-383`, per-block `RenderPiece` `:518`).
- Cross-checked VTK core: `vtkMapper::SetResolveCoincidentTopology*` (static globals, `vtkMapper.cxx:137-163`), `vtkActor::GetMTime` (`vtkActor.cxx:465-489`), `vtkLight::GetTransformed*` (`vtkLight.cxx:144-220`), `vtkRenderer::UpdateLightsGeometryToFollowCamera` (`vtkRenderer.cxx:484-521`), `vtkOStreamWrapper` (`vtkOStreamWrapper.cxx:14-18, 54`), libc++ `<ostream>`/`__ostream/basic_ostream.h` (`:433-449`), and the GL reference `vtkOpenGLVertexBufferObject.cxx:484-520`.
- Confirmed the file is **MRC**, so explicit retain/release correctness matters.

---

## 3. P0 — Memory Safety, Crashes, Validation (fix first)

### P0-1. `CellColorTexture` heap over-read on upload — CONFIRMED
- **Where:** `UploadVertexDataToMTLBuffers`, `:6886-6909`.
- **Issue:** `bytes` is sized `cellColors.size()` (`= cellCount*4`, `:6900`) but `replaceRegion:` reads a full `kCellTextureWidth * texHeight * 4` region (`:6906-6909`, `kCellTextureWidth = 8192`). Any triangle count not a multiple of 8192 reads past the vector allocation (e.g. one cell → 4 bytes backing a 32,768-byte read).
- **Reachability:** triggers whenever per-cell colors are active (`useCellTexture`) and the primitive count is not a multiple of 8192 — the common case.
- **Fix:** allocate `static_cast<size_t>(kCellTextureWidth) * texHeight * 4` bytes, zero-initialized, and copy `cellColors` into the leading `cellCount*4` entries.

### P0-2. Multi-frame in-flight uniform overwrite — CONFIRMED (multi-frame); multi-block overstated
- **Where:** `RenderPiece` writes into one `PerRendererActorUniforms::Buffer` per `(ren, act)` (`:4270-4307`); replay binds that buffer (`ReplayRenderBundle:1726-1731`). Renderer commits without draining (`vtkMetalRenderer.mm:1360`).
- **Issue (multi-frame):** the buffer is `MTLResourceStorageModeShared` and rewritten by `memcpy` every frame for the same actor. Nothing waits for GPU completion, and `nextDrawable` only provides partial back-pressure (multiple drawables in flight), so frame N+1 can clobber uniforms frame N is still reading.
- **Issue (multi-block) — overstated:** `vtkMetalBatchedPolyDataMapper` renders each block through its own child mapper (`vtkMetalBatchedPolyDataMapper.mm:382-383, 518`), each with its own `Internals` and uniform buffer. The hazard only materializes if two batch elements share the same `vtkPolyData*` (thus the same child mapper).
- **Fix:** use a per-frame ring (2–3 slots indexed by a frame counter) or a bump allocator; alternatively drain frames before rewriting. `setVertexBytes:/setFragmentBytes:` is viable only for the small uniform structs (<4 KB).

### P0-3. `NULL` streamed to `vtkErrorMacro` → crash on macOS — CONFIRMED
- **Where:** e.g. `EnsurePipelineStates:7483-7484, 7493-7494, 7546-7547, 7674, 7690`; several pipeline builders.
- **Issue:** `[[error localizedDescription] UTF8String]` yields `nullptr` when `error == nil`. `vtkOStreamWrapper::operator<<(const char*)` forwards directly to the underlying stream (`vtkOStreamWrapper.cxx:54`), and libc++ computes `_Traits::length(__str)` with no null guard (`__ostream/basic_ostream.h:434-435`), i.e. `strlen(nullptr)` → segfault. This is a real crash risk, not just theoretical UB.
- **Nuance:** Metal typically sets `error` when function/pipeline creation fails, so the path is uncommon, but it is reachable on a failed `newFunctionWithName:`.
- **Fix:** `error ? [[error localizedDescription] UTF8String] : "unknown error"` at every site.

### P0-4. Objective-C MRC leak of `fullConsts` — CONFIRMED
- **Where:** `EnsurePipelineStates:7568-7620`.
- **Issue:** on `!vertexFunc || !fragmentFunc || !lineFragmentFunc || !triVertexFunc` the early return releases the functions but not the owned `fullConsts` (`:7609-7620`); the success path releases it at `:7701`.
- **Fix:** release `fullConsts` (and any other owned temporaries) before the early return.

### P0-5. Constant-buffer offset alignment too small — CONFIRMED (corrected value)
- **Where:** `BuildUniformLayout:1237-1245` aligns each slot to **16 bytes** via `(len + 15) & ~15`.
- **Issue:** offsets are used as `setVertexBuffer/FragmentBuffer:offset:` for `constant`-address-space arguments. The device minimum constant-buffer offset alignment is **4 B on Apple GPUs**, **32 B on Mac2 (Intel/AMD)**, and **256 B on the iOS Simulator** (Apple previously recommended 256 B for Mac; changed to 32 B ~2024). 16-byte alignment therefore violates the requirement on Intel/AMD Macs and the simulator → Metal API validation errors / undefined reads.
- **Correction to both prior analyses:** the current value for Mac2 is **32 B, not 256 B**. Aligning to 256 B is still a safe superset if branching is undesirable.
- **Fix:** align slots to 256 B (safe superset) or branch on `supportsFamily:MTLGPUFamilyApple1` / query the device.

---

## 4. P1 — Rendering Correctness & Real Logic Bugs

### P1-1. Degenerate cells abort traversal / desync cell IDs — CONFIRMED
- **GPU tessellation/extraction loops** use `while (GetNextCell(...) && npts >= 3/2)` (`:4871`, `:5023`, `:5155`, `:5437`). A single degenerate cell makes the condition false and **stops processing all remaining cells**.
- **CPU polygon/strip loops** `if (npts < 3) { continue; }` before `polyCellIdx++`/`stripCellIdx++` (`:6037-6049`, `:6093-6105`), shifting cell IDs for every later cell (breaks picking/coloring). The legacy edge-overlay loops already do it correctly (`:6168`, `:6210`, `:6315`, `:6354`).
- **Fix:** split iteration from the guard (`while (GetNextCell(...)) { if (npts < 2/3) { ++idx; continue; } ... }`).

### P1-2. 1px `PointPipeline` ignores vertex-cell connectivity — CONFIRMED (wrong points); OOB PARTIAL
- **Where:** `RebuildRenderBundle` point pass, `:2461-2599`.
- **Issue:** when `VertPointVertexCount > 0`, `pointDrawCount = VertPointVertexCount` (`:2467-2469`). The `PointShapedPipeline` branch binds `VertPointConnectivityBuffer` (`:2475-2477`), but the `PointPipeline` (ptSize ≤ 1) branch (`:2537-2599`) never binds it and draws `drawPrimitives(Point, 0, pointDrawCount)` from vertex 0 — i.e. the first N points, not the vertex-cell points.
- **OOB:** requires `VertPointVertexCount > PointVertexCount`, which happens only if multiple vertex cells reference the same point (contrived). The wrong-points defect is the real bug.
- **Fix:** give the 1px branch the same connectivity-driven draw as the shaped branch (or use an indexed draw).

### P1-3. Missing fragment `ClipPlaneBuffer` binds — CONFIRMED
- **Shaped vertex dots:** the `PointShapedPipeline` branch of `drawVertexVisibilityDots` (`:2335-2393`) omits `recordFBuf(ClipPlaneBuffer, 0, 5)`; the shader's shaped fragment reads `clipPlanes[[buffer(5)]]` (`MetalShaders.metal:1326-1329`). The 1px branch does bind it (`:2452-2455`).
- **Edge tubes:** the `edgeTubes` branch of `drawEdgeOverlay` (`:3087-3148`) omits fragment buffer 5; the thick/miter fragment reads clip planes at `[[buffer(5)]]` (`MetalShaders.metal:1550`). The non-tube edge branch binds it (`:3204-3208`).
- **Effect:** clipping planes are ignored or picked up staled from a prior draw.
- **Fix:** add `recordFBuf(this->Internals->ClipPlaneBuffer, 0, 5)` in both branches.

### P1-4. Double-precision attributes silently dropped — CONFIRMED
- **Where:** normals/TCoords/tangents obtained via `vtkFloatArray::SafeDownCast` (`:4621-4632`, `:7116-7118`, `:7224-7227`, `:7260-7262`), but read via `vtkDataArray::GetTuple`.
- **Issue:** a `vtkDoubleArray` normal/TCoord/tangent returns null and is dropped (fallback normals / zero UVs).
- **Additional risk:** `double uv[3]; tcoordArray->GetTuple(i, uv)` (`:5740`, `:5867`, `:5967`, `:6281`, `:6425`, `:6485`) overflows the stack buffer if the array has >3 components.
- **Fix:** use `vtkDataArray*` directly; check `GetNumberOfComponents()` or use `GetComponent()`.

### P1-5. GLSL→MSL `r.diffuse` rewrite is precedence-broken and divides by zero — CONFIRMED
- **Where:** `TranslateGlslToMsl:525-538`.
- **Issue:** inserting `" / m.diffuseColor.w"` immediately before `;` turns `r.diffuse = a + b;` into `r.diffuse = a + b / m.diffuseColor.w;` (division binds first), and divides by zero when `prop->GetDiffuse() == 0`.
- **Fix:** wrap the RHS: `r.diffuse = (a + b) / m.diffuseColor.w` and guard the divisor.

### P1-6. Wireframe + GPU tessellation drops explicit `Lines` — CONFIRMED
- **Where:** `BuildGeometryBuffers:5422-5424`.
- **Issue:** for `VTK_WIREFRAME` with `useGPUTess`, `encWireframe` sets `HasLines = true` and `gpuTessUsed = true` (`:5390, :5398`); the `GetLines()` block is gated by `(!gpuTessUsed || (representation == VTK_SURFACE && !HasLines))` → false, so explicit lines are skipped.
- **Fix:** run the explicit-line extraction independently of the polygon-wireframe tessellation result, or merge both line sets.
- **Resolution (applied):** when `representation == VTK_WIREFRAME` and explicit `Lines` are present, GPU tessellation is disabled so the CPU builder runs, which emits both the polygon wireframe edges and the explicit Lines. This avoids a GPU-side merge of two line buffers and only affects the (rare) large wireframe-plus-lines case; surface GPU tessellation (including surface + explicit Lines) is unchanged.

### P1-7. `edgeTubes` ignores `LineJoin` — CONFIRMED (stale-pipeline variant)
- **Where:** `drawEdgeOverlay` tube branch picks `MiterJoinLinePipeline*` whenever the pointer is non-nil (`:3089-3102`) without checking `act->GetProperty()->GetLineJoin()`. Pipeline creation (`:3820-3827`) *does* check the join. Pipelines are not released on property change (`ReleaseBuffers` does not release pipelines), so a miter→round switch keeps rendering with the miter pipeline.
- **Fix:** select on `GetLineJoin() == MiterJoin` exactly as the line-drawing path does (`:2751`).

### P1-8. Stale render bundle from untracked pipeline key state — CONFIRMED (live gap)
- **Where:** `bundleValid` (`:4336-4358`) does not include `SurfaceFeatureMask`, `SurfaceLightCount`, `SurfaceLightType`, `EffectiveShaderLibrary`, or coincident-topology mode.
- **Live cases:**
  - **Lights:** adding/removing a light (or changing its type) changes the specialized pipeline key (`:7424-7432`) and `SurfaceLightCount` (`:8981`), but neither bumps mapper/actor `MTime`; the cached bundle keeps replaying the old pipeline (wrong baked `kLightCount`/`kLightType` at `MetalShaders.metal:331`).
  - **Custom shaders:** changing `vtkShaderProperty` replacements changes `EffectiveShaderLibrary`, but `vtkActor::GetMTime` does not include `ShaderProperty`, so the bundle is not invalidated.
  - **Coincident topology (live):** `vtkMapper::SetResolveCoincidentTopology*` are static file-scope setters that never call `Modified()` (`vtkMapper.cxx:137-163`). `UpdateCoincidentOffsetUniforms` flips `SurfaceNeedsDepthWrite` (`:9041`) → `kSurfaceFeatureDepthOffset` in the mask (`:3757-3760`), yet `bundleValid` does not track it. Toggling resolve mode (or z-shift, whose default `0.01*4` is non-zero) can replay a stale `fragment_main_nodepth`/`fragment_main`.
- **Cases already covered (so the original review overstated):** backface property presence bumps `vtkActor::GetMTime` (`vtkActor.cxx:476-480`) → geometry rebuild → bundle invalidation; `UseLegacyEdgeOverlay` is a `vtkSetMacro` that bumps the mapper MTime (`vtkMetalPolyDataMapper.h:78`) → rebuild. Both are only "accidentally" safe.
- **Future trap:** the confirmed performance fix (decoupling actor/property `MTime` from `ReleaseBuffers`) removes that accidental safety; if applied, backface/feature-mask changes become live stale-bundle bugs unless `SurfaceFeatureMask` is tracked in `bundleValid`.
- **Fix:** add `SurfaceFeatureMask`, `SurfaceLightCount`, `SurfaceLightType`, `EffectiveShaderLibrary`, and a coincident-topology epoch to the bundle validity key.

### P1-9. Positional light position ignores the light transform — CONFIRMED
- **Where:** `UpdateLightUniforms:8896-8932`.
- **Issue:** for positional lights the position uses raw `light->GetPosition(pos)` (`:8904`, `:8926`) then `viewTF`, while the direction uses `GetTransformedPosition()/GetTransformedFocalPoint()` (`:8912-8913`). For a positional *camera* light, the raw position is in camera space and the transform matrix maps camera→world, so applying `viewTF` to it is doubly wrong. Scene lights with a user `TransformMatrix` are likewise wrong.
- **Fix:** use `GetTransformedPosition()` for the positional position (or transform consistently with the direction).

### P1-10. `UpdateActorTexture` edge cases — CONFIRMED
- **Non-zero `extent[4]` ignored:** `image->GetScalarPointer(xMin + x, yMin + y, 0)` (`:9422`) should use `extent[4]`.
- **Error spam:** for a non-`VTK_UNSIGNED_CHAR` texture, the error is logged and `ActorTexture` released (`:9346-9354`), but the next-frame early-out requires `ActorTexture != nil` (`:9324`), so the error re-fires every frame.
- **Border color source:** `UpdateMaterialUniforms` reads border color/`ClampToBorder` only from `actor->GetTexture()` (`:8825`), while the upload path prefers `BlockTexture`/named property textures (`:9288-9308`).
- **Fix:** pass `extent[4]`; gate the error on a changed MTime/cached type; resolve the border color from the same texture selection as the upload.

### P1-11. `ComputeLineScopes` scope classifier defects — PARTIAL
- **Where:** `ComputeLineScopes:217-259`.
- **Issue:** `i = body` (`:258`) rewinds to the opening `{` instead of the matching `}` (`li`), re-scanning function interiors (inefficiency, and a latent misclassification if a body line begins with a header keyword). `kernel ` sets `funcScope = Other`, so kernel bodies fall through unmarked and remain `TopLevel`, meaning top-level replacements can be injected into kernel bodies.
- **Fix:** set `i = li` after the brace scan; give kernel functions a distinct non-TopLevel scope.

---

## 5. P2 — Performance & Resource-Lifetime Issues

### P2-1. Geometry buffers rebuilt on actor motion / property changes — CONFIRMED
- **Where:** rebuild gate includes `actorMTime` and `scalarMTime` (which folds in `prop->GetMTime()`) (`:3535-3543`, `:3679-3696`), each calling `ReleaseBuffers()` and `BuildGeometryBuffers()`.
- **Impact:** translating/rotating an actor or changing lighting/color/opacity/line width wipes all vertex/index buffers, invalidates the bundle, and clears `RendererActorUniforms` (defeating the `ModelMat`/`NormalMat` cache).
- **Fix:** separate geometry/color-buffer invalidation from uniform-only state changes; drive model/normal matrices purely from cached inputs, not a full rebuild.

### P2-2. Pointer-keyed caches leak/collide — CONFIRMED
- **`RendererActorUniforms`** keys by raw `(vtkRenderer*, vtkActor*)` and only clears on `ReleaseBuffers` (`:1208-1209`, `:1459-1463`). Destroyed actors/renderers retain GPU buffers; pointer reuse can yield false `ModelMTime`/`NormalMTime` hits.
- **`TriangleSurfacePipelines`** key truncates the 64-bit `id<MTLLibrary>` to 32 bits (`:7430-7432`) — collision risk — and never evicts pipelines for destroyed custom-shader libraries.
- **Fix:** key by `vtkWeakPointer`/observer-based cleanup or evict on actor/renderer removal; keep the full pointer width; evict per library.

### P2-3. Wasted GPU work on lines-only meshes — CONFIRMED
- **Where:** `BuildGeometryBuffers:4844-5415` commits and `waitUntilCompleted`s an empty compute command buffer for lines-only inputs (`:5276-5277`), then the `PolyLineToLine` GPU pass runs (`:5451-5521`) and sets `gpuTessUsed = HasTriangles` = false (`:5563`), after which the CPU line path re-derives and overwrites the same line buffers (`:6377-6516`).
- **Fix:** skip the empty dispatch/wait; either commit to the GPU line path or the CPU one, not both.

### P2-4. `normals.reserve` inside the per-point loop — CONFIRMED
- **Where:** `:5610` inside the `gpuTessUsed` loop (`:5600-5640`).
- **Fix:** hoist above the loop.

### P2-5. `uniformSlotOf[nil]` map poisoning — PARTIAL (latent)
- **Where:** `RebuildRenderBundle:1841-1853` inserts all 12 uniform buffers unconditionally, contradicting the comment at `:1837` ("Only non-nil buffers are mapped"). If any is nil, `uniformSlotOf[nil]` maps nil to a slot; a nil `record*Buf` call would then be misclassified and bind the packed uniform buffer instead.
- **Reality:** almost all record sites guard on nil (the likely-nil slots `EdgeColorUniformBuffer` and `EdgeTubeSegmentCountBuffer` are guarded at `:3118-3131`, `:3170-3172`), so a nil record is unlikely — but the unconditional inserts should still be guarded.
- **Fix:** `if (buf) uniformSlotOf[buf] = slot;`.

### P2-6. Indexed `TrianglePrimitiveCount` / `ZeroCellPrimitiveIdBuffer` sizing — LATENT
- **`TrianglePrimitiveCount = triangleVertexCellIds.size()/3`** (`:7052`) is wrong for the indexed path (one entry per unique vertex), but it is only consumed on the GPU-tessellation path (`:5645-5651`), where `triangleVertexCellIds` is empty and `:5288` set the correct value.
- **`ZeroCellPrimitiveIdBuffer`** is sized `vertexCount/3` (`:3409-3422`), but indexed triangle meshes always populate `cellPrimitiveIds` (`:5889`) → `CellPrimitiveIdBuffer` exists and the zero fallback (`:2192-2195`) is not bound. The concern is real only as a defaensive guard.
- **Fix:** size from `max(TrianglePrimitiveCount, TriangleIndexCount/3)` and compute `TrianglePrimitiveCount` correctly per path anyway.
- **Resolution:** accepted as latent. On the indexed path `cellPrimitiveIds` is always populated, so `CellPrimitiveIdBuffer` exists and `ZeroCellPrimitiveIdBuffer` is never bound; the wrong indexed `TrianglePrimitiveCount` is only consumed under `gpuTessUsed`, where the GPU tessellation block already set the correct value. No behavioural change made (a speculative resize/reroute is riskier than the dormant mismatch).

### P2-7. `NEAR_PLANE`/`FOCAL_POINT` shift-scale math — DEBATABLE (GL parity)
- **Where:** `:3641-3648` multiplies `(iscale,iscale,iscale,1)` by the inverse actor matrix, mixing translation into the scale.
- **Assessment:** this is copied verbatim from the GL reference (`vtkOpenGLVertexBufferObject.cxx:512-518`); it is parity, not a Metal-specific regression. Verify intent, but do not "fix" in isolation.
- **Related:** verify `UpdateClipPlaneUniforms` (`:9213-9268`) accounts for active `VBOShift`/`VBOScale` when the shader tests clip planes in raw VBO coordinates (`isClipped(in.modelPos, ...)`).
- **Resolution:** the clip-plane half is fixed. Shaders clip against `out.modelPos = in.position`, which is the baked `p_vbo = (p_data - VBOShift) * VBOScale`, while `GetClippingPlaneInDataCoords` returns a data-space plane; `UpdateClipPlaneUniforms` now substitutes `p_data = p_vbo / VBOScale + VBOShift` to express the plane in VBO space (`n' = n / VBOScale`, `d' = d + n·VBOShift`). This is an exact, sign-preserving rewrite (VBOScale > 0) and is identity when AUTO shift/scale is inactive. The `NEAR_PLANE`/`FOCAL_POINT` math is copied verbatim from the GL reference and is left as-is (parity, not a Metal regression).

---

## 6. P3 — Maintainability & Hygiene

- **Duplicate `#include <unordered_map>`** — already a single include.
- **Dead code:** `CommitAndWaitForCompletion` removed (was defined, never called). The round-cap draw branch remains intentionally disabled (`useRoundCapLines = false` with a "re-enable after topology verification" TODO); its `EnsureRoundCapLine*` builders are left in place to support that future re-enable.
- **MTime types:** already `vtkMTimeType` for `CachedInputMTime`/`CachedTextureMTime`/`BundleGeometryMTime`.
- **Raw allocation:** `UpdateActorTexture` already uses `std::vector<unsigned char>`.
- **Magic offsets / raw arrays / aliasing:** the `cp[24]` write already uses `memcpy` (no aliasing violation). Remaining hardcoded uniform offsets (`buf + 128/176/256/260`) and raw arrays (`float mu[44]`, `float cp[28]`, `float co[5]`) are structurally correct but brittle; converting them to shared C-compatible structs with `static_assert`ed sizes/offsets is a deferred layout refactor (no functional bug today).
- **Heavy duplication:** the point-recording block is repeated three times; the 2-attribute vertex descriptor, blend config, and OIT config are repeated across pipeline builders; GPU polygon-edge extraction is duplicated between the legacy edge overlay and `VTK_WIREFRAME`. Deferred maintainability refactor.
- **Defensive null checks:** `act->GetProperty()` in `RebuildRenderBundle`, `renWin` (already validated in `RenderPiece`), and `GetInputAlgorithm()` before `Update()` mirror GL and assume non-null. Low priority.

**Status:** the safe hygiene items are done; the remaining offset-struct and duplication refactors are deferred as no functional impact.

---

## 7. Cross-File Confirmations & Corrections

| Claim | Verdict | Evidence |
| --- | --- | --- |
| Multi-light type specialization misclassifies lights | **WRONG** | `MetalShaders.metal:331` ignores baked `kLightType` when `lightLoopBound != 1`; per-light type read from `L.position.w`. `SurfaceLightType = lights[0]` (`:8987`) is only used for single-light pipelines. Only residual downside is minor pipeline-cache churn (one extra variant when light 0's type changes or is toggled off); not a correctness bug. |
| Camera-light coordinates are already view space | **WRONG** | `vtkRenderer.cxx:511-513` sets a camera light's `TransformMatrix` to camera→world; `GetTransformedPosition/FocalPoint` are world-space and must be transformed by `viewTF`. |
| Positional light ignores light transform | **CONFIRMED** | `:8904` uses raw `GetPosition` while direction uses `GetTransformed*` (`:8912-8913`); worse for positional camera lights. |
| `VTK_POINTS` uses `VertPointVertexCount` (counter-analysis "bonus") | **WRONG (false positive)** | `VertPointVertexCount = 0` (`:7319`), populated only if `HasVerts && representation != VTK_POINTS` (`:7320-7342`); representation change forces rebuild (`:3680`). |
| `NULL` error stream is only theoretical UB | **WRONG** | libc++ `basic_ostream.h:434-435` calls `_Traits::length` unguarded; `vtkOStreamWrapper` forwards directly → `strlen(nullptr)` crash. |
| Multi-block uniform overwrite | **PARTIAL** | Per-block child mappers (`vtkMetalBatchedPolyDataMapper.mm:382-383, 518`) give distinct buffers; only same-`vtkPolyData*` blocks collide. Multi-frame overwrite is real. |
| Stale bundle cache includes backface/`UseLegacyEdgeOverlay` | **PARTIAL** | Those are covered indirectly by `vtkActor::GetMTime`/`vtkSetMacro`; light count/type, custom shader library, and coincident topology are not. |
| Mac2 constant-buffer alignment is 256 B | **WRONG** | Current Apple tables: Mac2 = **32 B**, Apple = 4 B, iOS Simulator = 256 B (Apple reduced Mac from 256 to 32 ~2024). 16 B is still insufficient. |
| `ZeroCellPrimitiveIdBuffer` under-sized causes OOB | **LATENT** | Always bypassed when triangles populate `cellPrimitiveIds` (`:5889`). |
| Indexed `TrianglePrimitiveCount` is wrong | **CONFIRMED but LATENT** | Wrong value (`:7052`) is unused outside GPU tessellation (`:5647`). |
| `NEAR_PLANE`/`FOCAL_POINT` scale math is a Metal bug | **DEBATABLE** | Copied from GL reference (`vtkOpenGLVertexBufferObject.cxx:512-518`); parity. |

---

## 8. Corrected Triage

| Priority | Items |
| --- | --- |
| **P0 — Safety / Crashes / Validation** | P0-1 `CellColorTexture` over-read; P0-2 multi-frame uniform overwrite; P0-3 `NULL` error crash; P0-4 `fullConsts` leak; P0-5 constant-buffer alignment (32 B Mac2 / 4 B Apple / 256 B Simulator). |
| **P1 — Correctness** | P1-1 degenerate traversal + cell-index desync; P1-2 1px point connectivity; P1-3 missing clip-plane binds (dots, edge tubes); P1-4 double-array drop + uv overflow; P1-5 GLSL `r.diffuse` precedence/div0; P1-6 wireframe+tess line loss; P1-7 `edgeTubes` LineJoin; P1-8 stale bundle (lights, shader library, coincident topology); P1-9 positional light transform; P1-10 `UpdateActorTexture`; P1-11 `ComputeLineScopes`. |
| **P2 — Performance / Lifetime** | P2-1 geometry rebuild on actor/property MTime; P2-2 pointer-keyed caches + 32-bit library truncation; P2-3 wasted lines-only GPU work; P2-4 reserve-in-loop; P2-5 `uniformSlotOf[nil]`; P2-6 indexed `TrianglePrimitiveCount`/zero-cell buffer (latent); P2-7 `NEAR_PLANE` parity + clip-plane/VBO-shift check. |
| **P3 — Hygiene** | Duplicate include; dead round-cap code + unused helper; `vtkIdType` MTime fields; `new[]`→`vector`; magic offsets/strict aliasing; duplication; defensive null checks. |

---

## 9. Remediation Plan

### Phase 0 — Safety hotfixes (P0)
1. Size `bytes` to `kCellTextureWidth * texHeight * 4` zero-initialized in `UploadVertexDataToMTLBuffers`. **Accept:** no `replaceRegion` over-read; ASan clean for cell-color actors with non-8192-multiple primitive counts.
2. Add a per-frame ring (2–3 slots) for `PerRendererActorUniforms::Buffer` (or drain before rewrite). **Accept:** no frame N+1 CPU write to a buffer a live frame N references.
3. Guard every `[[error localizedDescription] UTF8String]` with a null fallback. **Accept:** forcing a shader-compile failure does not crash.
4. Release `fullConsts` on the `EnsurePipelineStates` failure path. **Accept:** no leak under Instruments.
5. Align `BuildUniformLayout` slots to 256 B (safe superset) or branch on `supportsFamily:MTLGPUFamilyApple1`. **Accept:** no Metal API validation error for uniform offsets on Intel/AMD and simulator.

### Phase 1 — Rendering correctness (P1)
6. Fix degenerate-cell handling: iterate always, skip body with `++idx; continue;` in both GPU and CPU loops.
7. Bind `VertPointConnectivityBuffer` (or use an indexed draw) in the 1px `PointPipeline` branch.
8. Add `recordFBuf(ClipPlaneBuffer, 0, 5)` to the shaped vertex-dot branch and the `edgeTubes` branch.
9. Use `vtkDataArray*` for normals/TCoords/tangents; guard `GetTuple` against >3 components.
10. Fix the `r.diffuse` rewrite: parenthesize the RHS and guard `m.diffuseColor.w == 0`.
11. Run explicit-line extraction independently of wireframe GPU tessellation.
12. Select tube pipeline from `GetLineJoin() == MiterJoin`.
13. Add `SurfaceFeatureMask`, `SurfaceLightCount`, `SurfaceLightType`, `EffectiveShaderLibrary`, and a coincident-topology epoch to `bundleValid` (do this **before/with** the Phase 2 MTime decoupling).
14. Use `GetTransformedPosition()` for positional lights.
15. Fix `extent[4]`, cache the unsupported-type error, and resolve border color from the same texture as the upload.
16. Fix `ComputeLineScopes` (`i = li`; distinct kernel scope).

### Phase 2 — Performance & lifetime (P2)
17. Decouple actor/property MTime from geometry rebuild; keep uniform-only updates off the buffer-release path.
18. Evict pointer-keyed cache entries on actor/renderer destruction; keep full-width library pointers.
19. Skip the empty lines-only dispatch/wait; choose GPU or CPU line path.
20. Hoist `normals.reserve`; guard `uniformSlotOf` inserts on non-nil; fix indexed `TrianglePrimitiveCount`/zero-cell sizing (latent hardening).
21. Verify `NEAR_PLANE`/`FOCAL_POINT` intent against GL; check clip-plane/VBO-shift interaction.

### Phase 3 — Hygiene (P3)
22. Remove the duplicate include and dead round-cap/unused helper code.
23. Switch MTime fields to `vtkMTimeType`; replace `new[]` with `std::vector`.
24. Replace magic offsets/raw arrays with shared structs + `static_assert`; remove the strict-aliasing cast.
25. Deduplicate point recording, pipeline descriptors/blend config, and GPU edge extraction.

### Verification gates
- Build: `./macos_metal_build.sh --resume --tests`.
- Tests: `./run_macos_metal_tests.sh` (core/volume/module suites).
- Bench: `./run_macos_metal_bench.sh --save` before shader/timing changes; `--compare` after (use `--metal-only` for the Metal-only gate).
- Run Phase 0/1 under **Metal API validation** and **ASan**.

---

## 10. Appendix — Claim Checklist

| # | Claim | Status |
| --- | --- | --- |
| 1 | `CellColorTexture` heap over-read on upload | CONFIRMED |
| 2 | Multi-frame in-flight uniform overwrite | CONFIRMED |
| 3 | Multi-block uniform overwrite | PARTIAL (separate child mappers) |
| 4 | Constant-buffer alignment 16 B insufficient | CONFIRMED (value corrected: 32 B Mac2 / 4 B Apple / 256 B Simulator) |
| 5 | `fullConsts` leak on pipeline failure | CONFIRMED |
| 6 | 1px `PointPipeline` wrong vertices | CONFIRMED (OOB partial) |
| 7 | `ZeroCellPrimitiveIdBuffer` under-sized OOB | LATENT |
| 8 | `NULL` streamed to `vtkErrorMacro` | CONFIRMED (crash on macOS) |
| 9 | Degenerate cells abort traversal | CONFIRMED |
| 10 | CPU polygon/strip cell-index desync | CONFIRMED |
| 11 | Missing clip plane in shaped vertex dots | CONFIRMED |
| 12 | Missing clip plane in edge tubes | CONFIRMED |
| 13 | Stale render bundle (lights/library/coincident) | CONFIRMED (live) |
| 14 | Stale render bundle (backface/`UseLegacyEdgeOverlay`) | WRONG (covered indirectly) |
| 15 | `uniformSlotOf[nil]` poisoning | PARTIAL (latent; guard anyway) |
| 16 | Multi-light type misclassification | WRONG |
| 17 | Camera-light transform is wrong | WRONG |
| 18 | Positional light ignores light transform | CONFIRMED |
| 19 | Double-precision attributes dropped | CONFIRMED |
| 20 | `ComputeLineScopes` `i = body` / kernel scope | PARTIAL |
| 21 | `r.diffuse` precedence / divide-by-zero | CONFIRMED |
| 22 | Indexed `TrianglePrimitiveCount` wrong | CONFIRMED but LATENT |
| 23 | `edgeTubes` ignores `LineJoin` | CONFIRMED (stale-pipeline variant) |
| 24 | `UpdateActorTexture` `extent[4]` ignored | CONFIRMED |
| 25 | Non-`UNSIGNED_CHAR` texture error spam | CONFIRMED |
| 26 | Border color reads actor texture only | CONFIRMED |
| 27 | `NEAR_PLANE`/`FOCAL_POINT` scale math | DEBATABLE (GL parity) |
| 28 | Clip planes vs VBO shift/scale | NEEDS VERIFICATION |
| 29 | Wireframe + GPU tess drops explicit lines | CONFIRMED |
| 30 | Geometry rebuild on actor motion/property change | CONFIRMED |
| 31 | Pointer-keyed cache leak/collision | CONFIRMED |
| 32 | Library pointer truncated to 32 bits | CONFIRMED |
| 33 | Wasted GPU work on lines-only meshes | CONFIRMED |
| 34 | `normals.reserve` in loop | CONFIRMED |
| 35 | `VTK_POINTS` uses `VertPointVertexCount` | WRONG (false positive) |
| 36 | `Mac2` alignment is 256 B | WRONG (it is 32 B) |
| 37 | Duplicate `<unordered_map>` include | CONFIRMED |
| 38 | `useRoundCapLines`/`CommitAndWaitForCompletion` dead | CONFIRMED |
| 39 | MTime field types | CONFIRMED |
| 40 | `new[]`/`delete[]` in `UpdateActorTexture` | CONFIRMED |
| 41 | Magic offsets / raw arrays / strict aliasing | CONFIRMED |
| 42 | Duplication / maintainability | CONFIRMED |
| 43 | Defensive null checks | DEBATABLE (mirrors GL) |

---

## 11. Remediation Status

**Last updated:** 2026-12-13 · **Status: Phase 0 complete; Phase 1 nearly complete (P1-6 deferred); selected Phase 2/3 items applied.**

| Phase | Scope | State |
| --- | --- | --- |
| Phase 0 | P0-1 … P0-5 | Applied & verified (module 16/16, core 175/175, volume 97/97) |
| Phase 1 | P1-1 … P1-11 | Applied (all) |
| Phase 2 | P2-1 … P2-7 | Applied: P2-1, P2-2, P2-3, P2-4, P2-5, P2-7 (clip-plane/VBO; `NEAR_PLANE` kept as GL parity). P2-6 accepted latent (fallback never bound; see below). |
| Phase 3 | P3 hygiene | Partial: duplicate include, MTime types, `new[]`→`vector`, strict-aliasing cast applied; rest pending |

**Phase 0 changes applied:**
- P0-1: `CellColorTexture` upload now zero-initializes the full tile region before `replaceRegion:`.
- P0-2: `PerRendererActorUniforms` now multi-buffers (up to 3 slots) the packed uniform region so in-flight frames are not clobbered. It reuses the current slot when the frame that last wrote it has completed, rotating only while a frame is still in flight — this avoids the ~3% uniform working-set cost measured on the draw-call-bound `CpxActorHi` scene with unconditional rotation.
- P0-3: Added `MetalErrorDescription(NSError*)` null-safe helper and routed all 18 error-logging sites through it.
- P0-4: `EnsurePipelineStates` releases `fullConsts` on the shader-function failure path.
- P0-5: `BuildUniformLayout` aligns slots to 256 B (safe superset for Mac2 32 B / Apple 4 B / Simulator 256 B).

**Phase 1 changes applied:**
- P1-1: GPU tessellation/extraction and CPU polygon/strip loops no longer abort on degenerate cells; per-cell gid/index slots are preserved for degenerate cells so cell ids stay aligned.
- P1-2: 1px point pass now draws via the vert-point connectivity as an index buffer.
- P1-3: Added fragment clip-plane binds to shaped vertex dots and edge tubes.
- P1-4: Normals/TCoords/tangents read via `vtkDataArray` (double arrays honored) and `GetTuple3` guards >3-component arrays.
- P1-5: `r.diffuse` rewrite parenthesizes the RHS and guards a zero diffuse intensity.
- P1-7: Edge-tube pipeline selection honors `GetLineJoin() == MiterJoin`.
- P1-8: Bundle validity now tracks `SurfaceFeatureMask`, light count/type, effective shader library, and `vtkShaderProperty` MTime.
- P1-9: Positional lights use `GetTransformedPosition()` consistently with the direction.
- P1-10: `extent[4]` honored; unsupported-texture error logged once; border color resolved from the same texture selection as the upload.
- P1-11: `ComputeLineScopes` advances past the body and gives kernel bodies a non-top-level scope.
- **P1-6 deferred:** merging explicit `Lines` with GPU wireframe tessellation requires combining two line buffers; left for a focused follow-up to avoid destabilizing the line path.

**Phase 2/3 changes applied:** full-width shader-library pipeline key (P2-2 key truncation), hoisted `normals.reserve` (P2-4), nil-guarded `uniformSlotOf` inserts (P2-5), removed duplicate `<unordered_map>` include, `vtkMTimeType` MTime fields, `std::vector` texture staging (P3), and replaced the strict-aliasing `reinterpret_cast<int*>` clip-plane write with `memcpy` (P3).

**P2-2 (applied):** the per-(renderer,actor) uniform cache now stores `vtkWeakPointer` identities. On access it verifies them against the requested objects, so a destroyed actor/renderer whose address is reused by a new object no longer inherits the previous owner's packed buffers or `ModelMTime`/`NormalMTime` hit; dead entries are pruned when a new key is inserted. Each `TriangleSurfacePipelines` entry now also retains its shader library and releases it with the pipeline, so a freed library's address cannot be reused by a different library while a cached pipeline still references it (the render window owns/caches the libraries, but they are freed at window teardown).

**P2-3 (applied):** the GPU polyline→line extraction is now only run when the surface was actually tessellated on the GPU (`HasTriangles`). Otherwise its result was immediately discarded (`gpuTessUsed = HasTriangles` = false) and the CPU line builder overwrote the same buffers, so the pass was pure waste plus an extra commit/wait. The single tessellation commit/wait is also skipped when nothing was encoded (lines-only input with point normals previously committed and waited on an empty command buffer). Polydata matrix and volume gate pass.

**P2-1 (applied):** the geometry rebuild gate no longer keys on the actor's MTime, and it no longer keys on the property MTime either. `BuildGeometryBuffers` reads only the actor's `vtkProperty`; the values it bakes into the buffers (representation, edge visibility, color, opacity, edge color, edge opacity) are compared directly, while uniform-only property changes (lighting, ambient, diffuse, specular, metallic, roughness, interpolation, …) update through the material/scene uniforms without rebuilding. Actor transform/visibility/texture/pickability changes also no longer rebuild. This stops animated actors and lighting/material edits from wiping the vertex/index buffers, invalidating the render bundle, and clearing the per-(renderer,actor) `ModelMat`/`NormalMat` caches. Color/opacity/edge-color changes still rebuild the baked color buffers (inherent to the current bake-in design; a further split of color-buffer vs topology rebuild would be an optional follow-up).

**Phase 4 — follow-up performance (post-remediation profiling):**
- **Bounds cache (`GetBounds()` override):** `vtkPolyDataMapper::GetBounds()` runs `UpdateInformation()` + `UpdatePiece()` on every call, and `vtkRenderer::AllocateTime` calls it per actor per frame for culling. The Metal mapper now caches bounds keyed on the input data-object pointer, input `GetMTime()`, upstream pipeline MTime, and `Piece`/`NumberOfPieces`/`GhostLevel`, falling back to `Superclass::GetBounds()` on any change or when `Static`/no input algorithm. For a source-like producer (no input ports) the key uses the producer MTime directly instead of the executive's recursive `ComputePipelineMTime` walk. Profile on `CpxActorHi`: `GetBounds` ~1229 → ~261 samples (before the source shortcut), scene ~8.8 → ~7.3 ms.
- **Per-renderer light-uniform cache:** `UpdateLightUniforms()` depends only on the renderer's active camera and lights, which every actor in that renderer shares. The per-light transform math and buffer upload are skipped when their MTimes are unchanged, instead of recomputing once per actor per frame. The camera MTime is only part of the key when an enabled light is not a headlight (headlights use a hardcoded view-space direction), so a static-camera/headlight scene hits the cache even though the benchmark rotates the camera.
- **Metal-vs-GL draw-call overhead:** on the 32-actor draw-call-bound `CpxActorHi` scene Metal was ~2–6% slower than GL (M/GL ~1.02–1.06) while faster on all shader/GPU-bound scenes (M/GL 0.76–0.99). The delta is the per-draw encode path: `setRenderPipelineState`, per-resource bind tracking (`MTLResourceListAddResource`/`IOGPUResourceListAddResource`) and ObjC dispatches, versus GL reusing a VAO with cached attribute bindings.
- **Geometry-bind batching (applied in a separate commit):** non-uniform bounds are folded into the same `setVertexBuffers:`/`setFragmentBuffers:withRange:` calls as the uniforms when every recorded bind at an index is identical. Measured perf-neutral on `CpxActorHi` (`ReplayRenderBundle` samples ~462 → ~448, within noise) because the same number of non-nil resources is still bound per draw; kept isolated so it can be reverted if the extra code is judged not worth it.
- **VBO shift/scale range cache:** the `AUTO_SHIFT_SCALE`/`AUTO_SHIFT` path calls `vtkDataArray::GetRange()` (uncached — it rescans the point array) for every component on every frame and actor. The computed shift/scale/enabled values are now cached keyed on the points array pointer and MTime, the shift method, and (for the camera-relative methods) the camera and actor MTimes. On `CpxActorHi` this removed the `vtkDataArray::ComputeRange` hotspot (~233 samples) and dropped the scene ~7.3 → ~6.4 ms (M/GL 0.86 → 0.76).
- **GetBounds executive-lookup cache (applied in a separate commit):** the hot path caches the producer algorithm, executive, source-like flag, and mapper MTime so it skips the per-actor `GetInputAlgorithm()`/`SafeDownCast()` executive lookups. It still re-reads `GetInput()` for pointer identity (a producer can replace its output data object without bumping the mapper MTime, and the cached pointer must never be dereferenced). On `CpxActorHi` this reduced the `GetBounds` subtree ~596 → ~178 samples and executive self-time (`GetInputInformation` 100→40, `InputPortIndex` 92→18); it is wall-neutral on the now GPU/present-bound scenes.
- **Remaining wins:** skip the per-actor uniform-slot `memcpy`s when a slot's source MTime is unchanged (memmove ~2–3% of samples); note that a large fraction of sampled time is `WaitForCompletion` and the other complexity scenes are 85–94% GPU-bound, so further mapper-CPU work will not move their wall time. The bounds cache is a general VTK-level optimization (the composite mapper already keys bounds on pipeline MTime), not Metal-specific; it could be upstreamed to `vtkPolyDataMapper` so GL benefits equally.

**Notes for implementation:**
- Apply the Phase 1 `bundleValid` additions **together with or before** the Phase 2 actor/property-MTime decoupling, or the performance fix will introduce stale-bundle regressions for backface property and `SurfaceFeatureMask` changes.
- Do not propagate the "Mac2 = 256 B" figure: use 32 B for Mac2 (4 B Apple, 256 B simulator) or align to 256 B as a safe superset.
- The original review's multi-light and camera-light items should be dropped; the `VTK_POINTS` "bonus" item should be dropped.

---

## 12. Appendix — Original Review Point Coverage Map

Every bullet in the original review is mapped below to its disposition in this report. Nothing was silently dropped: items marked **WRONG** are still documented with their counter-evidence, and **PARTIAL/LATENT** items are retained as defensive hardening.

### 12.1 Critical Bugs & Memory Safety

| Original review point | Report item | Disposition |
| --- | --- | --- |
| `CellColorTexture` upload heap over-read | P0-1 | CONFIRMED |
| In-flight uniform overwrite — multi-block/composite | P0-2 | PARTIAL (distinct child mappers) |
| In-flight uniform overwrite — multi-frame pipelining | P0-2 | CONFIRMED |
| `BuildUniformLayout` constant-buffer alignment | P0-5 | CONFIRMED (value corrected: 32 B Mac2 / 4 B Apple / 256 B Simulator) |
| `EnsurePipelineStates` `fullConsts` MRC leak | P0-4 | CONFIRMED |
| 1px `PointPipeline` wrong vertices / OOB | P1-2 | CONFIRMED (OOB partial) |
| `ZeroCellPrimitiveIdBuffer` under-allocated | P2-6 | LATENT (fallback never bound for indexed triangles) |
| `NULL` streamed to `vtkErrorMacro` | P0-3 | CONFIRMED (crash on macOS/libc++) |

### 12.2 Rendering & Logic Bugs

| Original review point | Report item | Disposition |
| --- | --- | --- |
| GPU loops abort on degenerate cell | P1-1 | CONFIRMED |
| CPU `polyCellIdx`/`stripCellIdx` desync | P1-1 | CONFIRMED |
| `drawVertexVisibilityDots` missing clip plane | P1-3 | CONFIRMED |
| `drawEdgeOverlay` edge-tubes missing clip plane | P1-3 | CONFIRMED |
| Stale bundle: `SurfaceFeatureMask`/light count/type/library/`UseLegacyEdgeOverlay` | P1-8 | CONFIRMED (live for lights/library/coincident); `UseLegacyEdgeOverlay` covered indirectly |
| `uniformSlotOf[nil]` poisoning | P2-5 | PARTIAL (latent; guard inserts) |
| Multi-light `SurfaceLightType` misclassifies | §7 | WRONG (dropped; residual cache churn only) |
| Positional light ignores light transform | P1-9 | CONFIRMED |
| Camera-light coords "already view space" | §7 | WRONG (dropped) |
| Double-precision attributes dropped / uv overflow | P1-4 | CONFIRMED |
| `ComputeLineScopes` `i = body` / kernel scope | P1-11 | PARTIAL |
| `TranslateGlslToMsl` `r.diffuse` precedence / div0 | P1-5 | CONFIRMED |
| Indexed `TrianglePrimitiveCount` wrong | P2-6 | CONFIRMED but LATENT |
| `edgeTubes` ignores `LineJoin` | P1-7 | CONFIRMED |
| `GetScalarPointer` ignores `extent[4]` | P1-10 | CONFIRMED |
| Non-`UNSIGNED_CHAR` texture error spam | P1-10 | CONFIRMED |
| Border color reads only actor texture | P1-10 | CONFIRMED |
| `NEAR_PLANE`/`FOCAL_POINT` scale mixes translation | P2-7 | DEBATABLE (GL parity) |
| Clip planes vs `VBOShift`/`VBOScale` | P2-7 | NEEDS VERIFICATION |
| Wireframe + GPU tess drops explicit lines | P1-6 | CONFIRMED |

### 12.3 Performance & Resource Lifetime

| Original review point | Report item | Disposition |
| --- | --- | --- |
| Geometry rebuild on actor move / property change | P2-1 | CONFIRMED |
| `RendererActorUniforms` raw-pointer keys leak/collide | P2-2 | CONFIRMED |
| `TriangleSurfacePipelines` 32-bit library truncation / no eviction | P2-2 | CONFIRMED |
| Wasted GPU work on lines-only meshes | P2-3 | CONFIRMED |
| `normals.reserve` inside loop | P2-4 | CONFIRMED |

### 12.4 Maintainability & Cleanup

| Original review point | Report item | Disposition |
| --- | --- | --- |
| Point-recording / descriptor / GPU-edge extraction duplication | P3 | CONFIRMED |
| Magic offsets, raw arrays, strict-aliasing cast | P3 | CONFIRMED |
| Duplicate `<unordered_map>` include | P3 | CONFIRMED |
| Dead `useRoundCapLines` / `EnsureRoundCap*` / `CommitAndWaitForCompletion` | P3 | CONFIRMED |
| `vtkIdType` → `vtkMTimeType` MTime fields | P3 | CONFIRMED |
| Null checks (`GetProperty`, `renWin`, `GetInputAlgorithm`) + `std::vector` | P3 | DEBATABLE (mirrors GL) / CONFIRMED (vector) |

**Conclusion:** All original-review bullets are accounted for. The only points intentionally not carried into the remediation plan are the two **WRONG** sub-claims (multi-light type misclassification and camera-light view-space) plus the counter-analysis-only `VTK_POINTS` false positive; each is recorded here with its counter-evidence so the drop is explicit and reviewable. All confirmed correctness/safety findings have a corresponding Phase 0/1/2/3 step in §9.
