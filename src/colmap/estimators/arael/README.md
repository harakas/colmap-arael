# arael bundle adjustment backend

A bundle adjustment backend for COLMAP on [arael](https://crates.io/crates/arael),
a Levenberg-Marquardt solver with a Schur reduction and a supernodal
sparse Cholesky factorization, and the default backend of a build with
`ARAEL_ENABLED`. It solves the incremental mapper's
local and global bundle adjustments and the `bundle_adjuster` command
on the same problem the Ceres backend solves: the 2-row reprojection
residual under COLMAP's loss functions, every COLMAP camera model, rigs
with their sensor-from-rig poses, COLMAP's constant-parameter
settings, and position priors (`colmap pose_prior_mapper`,
`--Mapper.use_prior_position`) with the Ceres backend's alignment,
weighting and robust loss. The Ceres backend leaves the gauge free; this
one holds it itself (`BundleAdjustmentArael.gauge`). A registration's pose refinement
(`RefineAbsolutePose`) stays with Ceres; the structure-less
registration's bundle adjustment follows the backend.

The backend is a model crate (`src/lib.rs`), from which arael's build
tool generates a C library and a C++ interface (`capi/`, `cxx/`, both
committed), and an adjuster over that interface
(`../bundle_adjustment_arael.cc`). The model has one camera type for
every camera model: the camera model is data, the parameters of every
model are fields, and a camera's Hessian blocks are stored at the size
of its free parameters. The model reproduces the Ceres backend's cost:
the tests compare the two backends' costs on every camera model,
including the observations a model cannot project, and solve the same
problems with both to compare the optima
(`../bundle_adjustment_arael_test.cc`).

## Building

```
cmake -S . -B build -DARAEL_ENABLED=ON ...
```

The build needs a Rust toolchain (`cargo`) and builds the model crate's
C library, which the COLMAP libraries link. `ARAEL_ENABLED` is off by
default. The model needs arael 0.10.0 or later.

`ARAEL_GPU` builds GPU runtimes into the backend, for
`BundleAdjustmentArael.gpu` (see [On a GPU](#on-a-gpu)):

```
cmake -S . -B build -DARAEL_ENABLED=ON -DARAEL_GPU=cuda,hip ...
```

| `ARAEL_GPU` | GPU | needed at run time |
|---|---|---|
| `cuda` | NVIDIA | the CUDA driver library and NVRTC, CUDA's run-time compiler |
| `hip` | AMD | the HIP runtime and hipRTC, from ROCm |
| `metal` | Apple silicon | macOS |
| `cpu` | none: arael's CPU device runs the GPU kernels on the host, for tests | a C++ compiler (`c++`) |

The list is empty by default. A runtime loads its libraries when a
solve first uses it, so the build needs no CUDA toolkit and no ROCm,
and a build with a runtime runs on machines without that GPU.

After a change to the model (`src/lib.rs`), regenerate the interface
with [cargo-arael](https://crates.io/crates/cargo-arael) and commit it:

```
cd src/colmap/estimators/arael && cargo arael export
```

The crate's `Cargo.toml` limits the export to the C++ interface
(`interfaces = ["cxx"]`: `cxx/` and the `capi/` crate it builds on;
cargo-arael 0.10.0 or later).

## Using it

With `ARAEL_ENABLED`, every backend option defaults to `ARAEL`
(`DefaultBundleAdjustmentBackend()`). Ceres on the command line:

```
colmap mapper ... --Mapper.ba_local_backend CERES --Mapper.ba_global_backend CERES
colmap bundle_adjuster ... --BundleAdjustment.backend CERES
colmap automatic_reconstructor ... --Mapper.ba_backend ceres
colmap global_mapper ... --GlobalMapper.ba_backend CERES
```

In the GUI, the backend selectors (automatic reconstruction, bundle
adjustment, the mapper's local and global backend) list the backends
built in. Next to them, in the bundle adjustment dialog and in the
mapper's bundle adjustment options, a selector picks the GPU arael
solves on: the host, `AUTO` or one of the machine's GPUs by name.

The backend's options:

| option | default | meaning |
|---|---|---|
| `BundleAdjustmentArael.preset` | `WELL_CONDITIONED` | arael's damping and termination preset (`DEFAULTS`, `CONSERVATIVE`, `WELL_CONDITIONED`, `ILL_CONDITIONED`) |
| `BundleAdjustmentArael.driver` | `NIELSEN` | the damping schedule: the gain-ratio driver, or the preset's own fixed ladder (`PRESET`) |
| `BundleAdjustmentArael.initial_lambda` | preset's | initial damping |
| `BundleAdjustmentArael.gauge` | `TWO_CAMS_FROM_WORLD` | how the gauge is held: one frame's pose and one translation coordinate of a second held constant, three points held constant (`THREE_POINTS`), or not at all (`FREE`, as in the Ceres backend). The mapper's local bundle adjustment uses `THREE_POINTS` in place of the default |
| `BundleAdjustmentArael.lambda_floor` | preset's | the damping the solve never goes below. A free gauge needs one; the Ceres backend's is 1e-8 |
| `BundleAdjustmentArael.max_num_iterations` | 100 | iteration cap; the mapper passes its own local and global caps |
| `BundleAdjustmentArael.rel_precision` | 1e-6 | relative cost decrease below which an accepted step counts as small |
| `BundleAdjustmentArael.min_diagonal` | 1e-6 | floor under the damping scale of a parameter without curvature |
| `BundleAdjustmentArael.num_threads` | -1 | threads for every stage of the solve; -1 is every core, and the mapper passes its own thread count |
| `BundleAdjustmentArael.schur_policy` | `FORCE` | eliminate the points before factorizing (`AUTO`, `FORCE`, `NEVER`) |
| `BundleAdjustmentArael.schur_solve` | `FACTORIZE` | how the reduced camera system is solved (`FACTORIZE`, `ITERATIVE`, `ITERATIVE_IMPLICIT`) |
| `BundleAdjustmentArael.max_cg_iterations` | 200 | iteration cap of the conjugate-gradient solves |
| `BundleAdjustmentArael.ordering` | `AUTO` | elimination ordering (`AUTO`, `AMD`, `MARGINALIZE_FIRST`, `NATURAL`, `NESTED_DISSECTION`) |
| `BundleAdjustmentArael.block_supernodal`, `.envelope` | `AUTO` | the reduced system's factorization route (`AUTO`, `ALWAYS`, `NEVER`) |
| `BundleAdjustmentArael.mixed_precision` | 0 | factorize the reduced system in single precision and refine each solve against the double-precision system, at most `max_refinements` (4) steps, to a relative residual of `refine_tol` (1e-10) |
| `BundleAdjustmentArael.gpu` | `NONE` | the GPU to solve on (`NONE`, `AUTO`, `CUDA`, `HIP`, `METAL`, `CPU`); see [On a GPU](#on-a-gpu) |
| `BundleAdjustmentArael.gpu_index` | 0 | the GPU of that runtime, as the runtime numbers them; unused by `AUTO` |
| `BundleAdjustmentArael.gpu_assembly` | 1 | the GPU also assembles and runs the solver loop; 0 leaves the assembly on the host |
| `BundleAdjustmentArael.gpu_wide` | `DEFAULT` | the scalar the GPU computes in: `F64`, or `DF32` (two single-precision numbers, about 48 bits); `DEFAULT` is `F64`, and `DF32` on Metal |
| `Mapper.ba_local_gpu` | 0 | local bundle adjustment and the structure-less registration's pose refinement on the GPU too |
| `BundleAdjustmentArael.save_dir` | empty | a directory the solves save their cases to; see [Saving a solve](#saving-a-solve) |

In pycolmap the same options are `BundleAdjustmentOptions.backend`
(`pycolmap.BundleAdjustmentBackend.ARAEL`) and
`BundleAdjustmentOptions.arael` (`pycolmap.AraelBundleAdjustmentOptions`);
for the mapper, `IncrementalPipelineOptions.ba_local_backend`,
`ba_global_backend` and `ba_arael`, which it passes to every solve
with its own iteration caps and thread count. An arael solve returns a
`pycolmap.AraelBundleAdjustmentSummary`: iterations, costs, the
termination, the linear solver's route, what ran on the GPU, wall time
and, with a record or at log level 3, the per-phase times.

**Records.** `--BundleAdjustment.report_path <file>` appends one JSON
line per bundle adjustment of either backend: call site, backend,
problem size, iterations, costs, termination, threads, time; for arael
also the attempts that were not accepted, what the threads and the GPU
did, and where the setup time went.
The reconstruction benchmark (`benchmark/reconstruction/evaluate.py`)
takes `--ba_backend arael` and `--ba_report`.

**Log.** arael's warnings and errors go to COLMAP's log, prefixed
`arael:`; at log level 3 so does its per-attempt trace.

**Camera models:** all of COLMAP's, EQUIRECTANGULAR included (its
image width and height stay constant, as in the Ceres backend). An
observation a model cannot project has a zero residual in both
backends: for most models a point behind the camera; the division
models project such points and fail only on a negative discriminant;
EQUIRECTANGULAR fails only for a point at the camera centre.

**Where the two backends differ.** arael's stop criterion is a
relative cost decrease (`rel_precision`, 1e-6); the mapper runs Ceres
with a gradient tolerance of 10 for the local and 1 for the global
adjustment and the function and parameter tolerances at 0. arael runs
every stage of a solve on the mapper's thread count; COLMAP runs Ceres
on one thread below its residual threshold.

### On a GPU

With a build that has a GPU runtime (`ARAEL_GPU`):

```
colmap mapper ... --BundleAdjustmentArael.gpu AUTO
colmap bundle_adjuster ... --BundleAdjustmentArael.gpu CUDA
```

`AUTO` solves on the machine's GPU among the build's runtimes: a
discrete GPU before an integrated one, then CUDA before HIP before
Metal. Without a GPU it solves on the host. A runtime by name solves on
that runtime's GPU number `gpu_index`; a runtime the build lacks stops
COLMAP with an error.

The GPU assembles the gradient and the Hessian, eliminates the points,
factorizes the reduced camera system and runs the solver loop. The host
analyses the problem's structure, once per solve. A GPU solve reaches
the host's result to rounding.

The mapper solves its global bundle adjustments on the GPU. Its local
bundle adjustments and the structure-less registration's pose
refinement stay on the host: they are small, and a GPU's setup costs
them more than it saves. `--Mapper.ba_local_gpu 1` moves them to the
GPU too.

A solve's summary and record say what ran on its GPU, for example
`cuda:0 NVIDIA GeForce RTX 4090 (sm_89), wide f64, assembly, solves and
loop, f64 factor`.

- A build's first solve on a GPU compiles the GPU kernels and caches
  them on disk; that solve takes seconds longer.
- The envelope factorization and the implicit conjugate gradients run
  on the host. With a GPU, `envelope AUTO` does not take the envelope
  route; `envelope ALWAYS` and `schur_solve ITERATIVE_IMPLICIT` leave
  the GPU unused, and the log says so.
- Metal has no double precision: a solve there needs
  `mixed_precision`, and the host assembles. The fork is not tested on
  Metal.

### Saving a solve

`--BundleAdjustmentArael.save_dir <dir>` saves solves as cases: the
model before the solve as JSON (`<site>-<process>-<n>.json`) and beside
it the solve's settings and record (`.solve.json`). A case is kept when
its solve had at least `save_min_failures` (1) failed factorizations; 0
keeps every solve. A process keeps at most `save_max_cases` (50); 0 for
no limit.

The model crate's replay example solves a case again without COLMAP,
with the saved settings or with others:

```
cd src/colmap/estimators/arael
cargo run --release --features gpu-cuda --example replay -- <case>.json \
    [--gpu none|cuda|hip|cpu] [--mixed on|off] [--threads N] [--verbose] [--rounds N]
```

## Benchmark

Two tables with different claims: the solver table times both
backends on the same bundle adjustment problems, and a second run of
it adds COLMAP's GPU backend, caspar; the pipeline table runs the
mapper end to end with each backend as shipped.

**Setup.** One machine: AMD Ryzen 9 7950X3D (16 cores), 93 GB, Linux
6.8; an Ubuntu 24.04 container with COLMAP upstream `fa089062` and
this branch up to `84f59d05` (the backend and the benchmark changes),
built with `ARAEL_ENABLED=ON`; Ceres 2.2.0 and SuiteSparse 7.6 from
Ubuntu's packages, OpenBLAS 0.3.26, arael 0.9.3. Columns: `ceres` and
`arael` at 8 threads, `ceres-1` and `arael-1` at 1 thread, each backend
on its defaults; one run at a time.

**Scenes.** 34 scenes from the datasets of COLMAP's reconstruction
benchmark (`benchmark/reconstruction/`), named `dataset/category/scene`
as it names them. Each scene was extracted and matched once on the
machine, and every column of a scene starts from the same matches. A
scene runs in one or two camera setups: one camera per image, one
camera shared by all images, or one camera per image folder.

| dataset | scenes | camera setups |
|---|---|---|
| ETH3D DSLR | pipes, courtyard, delivery_area, facade, bridge | per image, shared |
| ETH3D rig | terrains | per folder, per image |
| ETH3D rig | delivery_area | per image |
| IMC 2023 | bike, kyiv-puppet-theater, cyprus, piazza_san_marco, sagrada_familia, dioscuri, british_museum, lincoln_memorial_statue, brandenburg_gate | per image |
| IMC 2024 | transp_obj_glass_cup, dioscuri, multi-temporal-temple-baalshamin, church, lizard | per image |
| BlendedMVS | 5b908d3dc6ab78485f3d24a9, 5ba19a8a360c7c30c1c169df, 5bf3a82cd439231948877aed, 5bb8a49aea1cfa39f1aa7f75 | per image, shared |
| BlendedMVS | 5b558a928bbfb62204e77ba2 | per image |
| TartanAir v2, panoramas rendered as perspective views | UrbanConstruction-easy-P000, OldTownWinter-hard-P001, House-easy-P000, Office-hard-P006, AbandonedFactory-easy-P000, Hospital-hard-P000, Gascola-easy-P003, Ruins-hard-P000 | per folder |

The ETH3D rig scenes run without their rig configuration: no rig
constraint between their cameras. Four of the scenes are large:
`imc2023/phototourism/brandenburg_gate`, `imc2024/all/lizard`,
`eth3d/rig/delivery_area` and `blended-mvs/BlendedMVS/5b558a928bbfb62204e77ba2`.

### Solver table: the same problem for every column

The problems are 81 global bundle adjustments of the mapper, three per
scene from 27 scenes: every scene except pipes, bike,
UrbanConstruction-easy-P000 and the four large ones. They come from
one Ceres mapper run per scene (one camera per folder for TartanAir
and `eth3d/rig/terrains`, one camera per image otherwise), which
writes snapshots of its reconstruction (`--Mapper.snapshot_path`)
after a registration and its local bundle adjustment: the state the
next global bundle adjustment receives. Per scene, the first snapshot
with at least 10 frames, the middle one and the last one ("early",
"middle", "late").

Each column solves the mapper's global bundle adjustment on the
snapshot (trivial loss, focal length and extra parameters refined,
principal point fixed), timed around building the adjuster and
solving, at the fewest iterations that bring its cost within 1e-5
relative of its own converged cost; median of 5 rounds. On 76 problems
every column reaches the same result: the RMS reprojection errors
agree to 5e-6 relative. The figures below are over those 76. On the
other five:

| problem | Ceres: iterations to its result, cost | arael: iterations to its result, cost |
|---|---|---|
| imc2024/all/transp_obj_glass_cup, early | 34, 200.546 | 529, 193.393 |
| imc2024/all/transp_obj_glass_cup, middle | 726, 112.829 | 374, 112.831 |
| imc2024/all/transp_obj_glass_cup, late | 1001 (at the cap), 469.239 | 403, 479.065 |
| imc2024/all/dioscuri, early | 5, 1792.66 | 16, 1792.49 |
| imc2023/phototourism/sagrada_familia, early | 1001 (at the cap), 54706.8 | 489, 54849.6 |

| | ceres | ceres-1 | arael | arael-1 |
|---|---|---|---|---|
| time to convergence, 76 problems [s] | 58.8 | 86.4 | 10.2 | 21.7 |
| problems converged in 1 or 2 iterations | 51 | 51 | 69 | 69 |

How many times longer Ceres took than arael on the same problem:

| | geometric mean | min | max |
|---|---|---|---|
| both at 8 threads | 5.4 | 1.9 | 34.5 |
| both at 1 thread | 4.0 | 1.4 | 15.3 |
| Ceres at 8 threads, arael at 1 | 3.0 | 0.8 | 18.8 |

Three of the problems, each the late snapshot of its scene, time to
convergence in seconds:

| problem | frames | observations | ceres | ceres-1 | arael | arael-1 |
|---|---|---|---|---|---|---|
| imc2023/phototourism/sagrada_familia | 90 | 599745 | 2.87 | 3.62 | 0.43 | 0.95 |
| imc2023/phototourism/british_museum | 170 | 750309 | 4.67 | 6.26 | 0.69 | 1.52 |
| tartanair-v2-perspective/infrastructure/Hospital-hard-P000 | 50 | 99627 | 0.60 | 1.36 | 0.07 | 0.13 |

### Solver table on the GPU: caspar

caspar is COLMAP's bundle adjustment on an NVIDIA GPU
(`CASPAR_ENABLED`). This run adds it to the solver table's columns on
the same machine's GPU, an NVIDIA GeForce RTX 4090 (driver 575.64.03,
CUDA 12.9).

caspar runs in single precision, its default (column `caspar`), and in
double precision (`CASPAR_USE_DOUBLE`, column `caspar-f64`), on 57
problems picked as for the solver table from its ETH3D, IMC and
BlendedMVS scenes.

**Time to one target.** caspar stops at a higher cost than the other
columns. Relative to the lowest cost any column reached on a problem,
caspar's converged cost is higher by a median of 4e-5 (at most 1.4e-2)
in single precision and 3e-8 (at most 8e-3) in double precision; Ceres
and arael are within 7e-7. Timing each column to its own converged
cost, as the solver table does, would credit caspar for stopping
early. Here every column is timed to one target per problem, that
lowest cost plus a relative tolerance, at the fewest iterations that
reach it: the median of the five timed rounds where those rounds meet
the target, otherwise the single solve at that iteration count from the
search for it. A cost 1e-4 higher in relative terms is a reprojection
RMS 5e-5 higher.

Problems that reach the target, of 57:

| tolerance | ceres, ceres-1, arael, arael-1 | caspar | caspar-f64 |
|---|---|---|---|
| 1e-5 | 57 | 16 | 47 |
| 1e-4 | 57 | 36 | 54 |
| 1e-3 | 57 | 54 | 56 |

Time over the problems every column reaches [s]:

| tolerance | problems | ceres | ceres-1 | arael | arael-1 | caspar | caspar-f64 |
|---|---|---|---|---|---|---|---|
| 1e-5 | 16 | 21.5 | 26.8 | 3.33 | 7.29 | 1.66 | 2.61 |
| 1e-4 | 36 | 41.7 | 50.8 | 6.98 | 13.7 | 3.59 | 6.10 |
| 1e-3 | 54 | 45.5 | 55.1 | 8.05 | 15.4 | 3.30 | 4.00 |

Seven of the problems, the time to a tolerance of 1e-5 in seconds, and
caspar's to 1e-4 in the last column ("-": not reached within the cap
of 1000 iterations). On these problems Ceres and arael reach the target
in one to six iterations; caspar in 4 to 18 on the large ones and in
over a hundred, or not at all, on the small ones.

| problem | observations | ceres | arael | caspar | caspar-f64 | caspar, 1e-4 |
|---|---|---|---|---|---|---|
| blended-mvs/BlendedMVS/5bb8a49aea1cfa39f1aa7f75, late | 1098526 | 4.97 | 0.91 | - | 0.86 | 0.26 |
| eth3d/rig/terrains, late | 798249 | 2.97 | 0.44 | 0.11 | 0.22 | 0.10 |
| imc2023/phototourism/british_museum, late | 724971 | 4.57 | 0.67 | - | 0.46 | 0.14 |
| imc2023/phototourism/lincoln_memorial_statue, late | 528472 | 4.29 | 0.56 | 0.08 | 0.17 | 0.07 |
| eth3d/dslr/courtyard, early | 57275 | 0.17 | 0.03 | - | 0.96 | 0.23 |
| imc2024/all/church, early | 40871 | 0.14 | 0.03 | - | 6.78 | - |
| imc2023/heritage/cyprus, early | 15459 | 0.06 | 0.01 | - | - | - |

### Pipeline table: as shipped

The mapper run end to end with each backend on its defaults. Each
scene other than the four large ones runs in each of its camera
setups in all four columns, with two random seeds (one for pipes, bike
and UrbanConstruction-easy-P000): 76 runs per column. The four large
scenes run once, with one camera per image, in the 8-thread columns
only: 312 runs in all. It reports what a user of each backend gets:
registered images, pose accuracy (AUC, the area under the pose-error
curve, at 0.5, 1, 5 and 10 degrees), reprojection quantiles, mapper
wall time, bundle adjustment time from the records, peak memory.

The table is labelled as shipped because its columns do not solve the
same problems: the mapper's path diverges after the first solve.

Totals over the 76 runs of every column:

| | ceres | ceres-1 | arael | arael-1 |
|---|---|---|---|---|
| mapper [s] | 7248 | 12296 | 2282 | 3738 |
| bundle adjustment, global [s] | 4026 | 8347 | 576 | 1512 |
| bundle adjustment, local [s] | 1184 | 1618 | 317 | 694 |
| bundle adjustment share of the mapper | 72% | 81% | 39% | 59% |

How many times longer Ceres took than arael on the same run at the
same thread count, geometric mean over the runs of each camera setup:

| camera setup | mapper, 8 threads | mapper, 1 thread | global bundle adjustment, 8 threads | global bundle adjustment, 1 thread |
|---|---|---|---|---|
| one camera per folder (TartanAir, ETH3D rig) | 3.0 | 3.0 | 6.6 | 6.0 |
| one camera per image | 2.7 | 2.5 | 5.5 | 4.3 |
| one shared camera | 2.4 | 1.9 | 4.7 | 3.6 |

Three of the scenes, one camera per image, mapper wall time in seconds
(means over the two seeds):

| scene | images | ceres | ceres-1 | arael | arael-1 |
|---|---|---|---|---|---|
| imc2023/phototourism/sagrada_familia | 90 | 499 | 1146 | 120 | 300 |
| imc2023/phototourism/british_museum | 176 | 525 | 847 | 144 | 215 |
| eth3d/rig/terrains | 660 | 395 | 800 | 87 | 145 |

arael's peak memory divided by Ceres's, per run: 0.95 (geometric
mean), 0.40 to 1.14.

Quality: the median difference in AUC at 5 degrees between the two
8-thread columns is 0.00 over their 80 runs, and both register the
same number of images on 73 of them. The runs that differ go both
ways; the one where arael is clearly worse is `imc2024/all/lizard`
with one camera per image (one seed): AUC5 36.4 against 56.1. On that
run 26 of arael's 200 global solves ran to the iteration cap. At 1
thread the columns register the same number of images on 69 of the 76
runs; the one where arael is clearly worse is `imc2023/haiper/bike`
with one camera per image, seed 0: AUC5 1.9 against 51.0, 13 of 15
images registered against 15.

## What the fork changes

- The backend: the model crate and its generated interface, the
  adjuster, the options, the pycolmap bindings, the tests.
- Bundle adjustment records for both backends
  (`BundleAdjustment.report_path`).
- The mapper passes its thread count, the record path and the backend
  options to every solve; `automatic_reconstructor` accepts every
  `Mapper` option.
- The reconstruction benchmark: the backend flag, the records and
  their summary, pass-through COLMAP arguments, peak memory,
  reprojection quantiles, bounded library thread pools, matching
  skipped on a matched database; panorama scenes take the mapper
  flags and render on the given thread count.
- Fixes: the automatic reconstructor dropped the log level; the
  structure-less registration's pose refinement ignored the backend.
