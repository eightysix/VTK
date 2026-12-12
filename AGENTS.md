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
