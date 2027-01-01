# AGENTS.md

## Build Commands

To build the project, run:

```
./ios_metal_build.sh --resume
```

For macOS (without tests), build with:

```
./macos_metal_build.sh --resume
```

To build with tests, add `--tests`:

```
./macos_metal_build.sh --resume --tests
```

## Test Commands

After a `--tests` build, run the Metal test suites with:

```
./run_macos_metal_tests.sh
```

This runs the core (`RenderingCoreCxx-Metal`), volume (`RenderingVolumeCxx-Metal`),
and module (`RenderingMetal`) suites against `build_macos_metal`. Use `--suite
core|volume|module` to select one, `-j N` for parallelism, or `--no-run` to
analyze/export the last core/volume run. Tests render to the WindowServer and
require a GUI login session.

## Benchmark Commands

After a `--tests` build, record a same-machine Metal/GL rendering baseline and
check later shader/mapper changes against it:

```
./run_macos_metal_bench.sh --save
./run_macos_metal_bench.sh --compare
```

The default `standard` profile includes the latest post-cull volume matrix
(`volume_suite_handoff.md` plus `perf_investigation_part2.md`: NIFTI identity
and DICOM Y at 1024/2048, SD4/SD0.5, plus VolumeRayCast) and poly-data mapper
complexity scenes (`polydata-*`: CpxGeom/CpxPoint/CpxCell/CpxActor,
CompositePolyDataMapper, Glyph3DMapper, PolyDataMapper2D, Texture). Use
`--profile quick` for the 1024-only volume subset, `--profile full` for
4096/oblique/preset volume cases, and
`--tolerance N` to change
the default 10% gate. `--compare` fails only when both Metal ms and M/GL
regress beyond tolerance (or Metal alone with `--metal-only`). The script does
not build; it rejects a binary older than the Metal shader/mapper sources.
Benchmarks render to the WindowServer and require a GUI login session.
