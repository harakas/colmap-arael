# arael bundle adjustment backend

A bundle adjustment backend for COLMAP on [arael](https://crates.io/crates/arael),
a Levenberg-Marquardt solver with a Schur reduction and a supernodal
sparse Cholesky factorization, on the host or on a GPU (NVIDIA, AMD,
Apple silicon), and the default backend of a build with
`ARAEL_ENABLED`. It solves the incremental mapper's local and global
bundle adjustments, the global mapper's and the `bundle_adjuster`
command's on the same problem the Ceres backend solves: the 2-row
reprojection residual under COLMAP's loss functions, every COLMAP
camera model, rigs with their sensor-from-rig poses, COLMAP's
constant-parameter settings, and position priors (`colmap
pose_prior_mapper`, `--Mapper.use_prior_position`) with the Ceres
backend's alignment, weighting and robust loss. It leaves the gauge free,
as the Ceres backend does, except in the incremental mapper's local
bundle adjustment, which holds it with three points.

It also refines the pose of an image at its registration
(`RefineAbsolutePose`, `../pose_arael.cc`), with the focal length and the
extra parameters when the mapper asks for them. The mapper's local backend
(`Mapper.ba_local_backend`) selects the solver. The model has the same
residuals and Cauchy loss as the Ceres solve and no f32 or GPU form: it runs
in f64 on one host thread. Ceres solves a refinement with a position prior
or with a covariance. The structure-less registration's pose refinement is a
bundle adjustment, with the backend's precision and GPU.

The backend is a model crate (`src/lib.rs`), from which arael's build
tool generates a C library and a C++ interface (`capi/`, `cxx/`, both
committed), and an adjuster over that interface
(`../bundle_adjustment_arael.cc`). The model has one camera type for
every camera model: the camera model is data, the parameters of every
model are fields, and a camera's Hessian blocks are stored at the size
of its free parameters. The model reproduces the Ceres backend's cost:
the tests compare the two backends' costs on every camera model and
loss function, including the observations a model cannot project, and
solve the same problems with both to compare the optima
(`../bundle_adjustment_arael_test.cc`).

## Building

```
cmake -S . -B build ...
```

`ARAEL_ENABLED` builds the backend. It is on by default, and off by
default on Windows, where the backend's build is not supported yet.
The build needs a Rust toolchain (`cargo`; the configuration stops
without one) and builds the model crate's C library, which the COLMAP
libraries link; its release build with the default options takes about
two minutes on a 16-core machine. The build fetches arael from
crates.io. COLMAP without the backend:

```
cmake -S . -B build -DARAEL_ENABLED=OFF ...
```

`ARAEL_GPU` names the GPU runtimes built into the backend, for
`BundleAdjustmentArael.gpu` (see [On a GPU](#on-a-gpu)). The default,
`auto`, takes `metal` on macOS and `cuda,hip` elsewhere; `none` takes
no runtime; a list names them:

```
cmake -S . -B build -DARAEL_GPU=cuda,hip,cpu ...
```

| `ARAEL_GPU` | GPU | needed at run time |
|---|---|---|
| `cuda` | NVIDIA | the CUDA driver library and NVRTC, CUDA's run-time compiler |
| `hip` | AMD | the HIP runtime and hipRTC, from ROCm |
| `metal` | Apple silicon | macOS |
| `cpu` | none: arael's CPU device runs the GPU kernels on the host, for tests | a C++ compiler (`c++`) |

A runtime loads its libraries when a solve first uses it, so the build
needs no CUDA toolkit and no ROCm, and a build with a runtime runs on
machines without that GPU: `BundleAdjustmentArael.gpu` is `NONE` by
default, `AUTO` solves on the host when it finds no GPU, and a GPU
asked for by name whose libraries are missing is an error.

`ARAEL_F32` builds the single-precision model into the backend, for
`BundleAdjustmentArael.precision F32` and for solves on a GPU by
default. It is on by default. Without it the model crate builds one
model, in less time, and every solve is in f64:

```
cmake -S . -B build -DARAEL_F32=OFF ...
```

After a change to the model (`src/lib.rs`), regenerate the interface
with [cargo-arael](https://crates.io/crates/cargo-arael) and commit it:

```
cd src/colmap/estimators/arael && cargo arael export
```

The crate's `Cargo.toml` limits the export to the C++ interface
(`interfaces = ["cxx"]`: `cxx/` and the `capi/` crate it builds on) and
puts the single-precision model behind the crate's `f32` feature
(`root-features`, which needs cargo-arael 0.11.0 or later).

## Using it

With `ARAEL_ENABLED`, every backend option defaults to `ARAEL`
(`DefaultBundleAdjustmentBackend()`). Ceres on the command line:

```
colmap mapper ... --Mapper.ba_local_backend CERES --Mapper.ba_global_backend CERES
colmap bundle_adjuster ... --BundleAdjustment.backend CERES
colmap automatic_reconstructor ... --Mapper.ba_backend ceres
colmap global_mapper ... --GlobalMapper.ba_backend CERES
```

`automatic_reconstructor` applies the selected backend, arael GPU and
`BundleAdjustmentArael.schur_grouping` to whichever mapper it runs.

In the GUI, the backend selectors (automatic reconstruction, bundle
adjustment, the mapper's local and global backend, the global mapper's
bundle adjustment) list the backends built in; the bundle adjustment
dialog and the global mapper's bundle adjustment tab show the options
of the chosen backend only, the thread count among them in the dialog.
Next to them, in the automatic reconstruction and bundle adjustment
dialogs, in the mapper's bundle adjustment options and in the global
mapper's, a selector picks the GPU arael solves on: the host, `AUTO` or
one of the machine's GPUs by name.

The backend's options:

| option | default | meaning |
|---|---|---|
| `BundleAdjustmentArael.preset` | `WELL_CONDITIONED` | arael's damping and termination preset (`DEFAULTS`, `CONSERVATIVE`, `WELL_CONDITIONED`, `ILL_CONDITIONED`) |
| `BundleAdjustmentArael.driver` | `NIELSEN` | the damping schedule: the gain-ratio driver, or the preset's own fixed ladder (`PRESET`) |
| `BundleAdjustmentArael.initial_lambda` | by model and gauge | the damping a solve starts from; see the [table below](#damping) |
| `BundleAdjustmentArael.gauge` | `FREE` | how the gauge is held: not at all (`FREE`, as in the Ceres backend), or by three points held constant (`THREE_POINTS`). The mapper's local bundle adjustment uses `Mapper.ba_local_gauge` |
| `BundleAdjustmentArael.lambda_floor` | by model and gauge | the damping a solve never goes below; see the [table below](#damping) |
| `BundleAdjustmentArael.max_num_iterations` | 100 | iteration cap; the mapper passes its own local and global caps |
| `BundleAdjustmentArael.rel_precision` | 1e-6 | relative cost decrease below which an accepted step counts as small |
| `BundleAdjustmentArael.patience` | preset's (1) | small steps in a row that end the solve |
| `BundleAdjustmentArael.min_diagonal` | 1e-6 | floor under the damping scale of a parameter without curvature |
| `BundleAdjustmentArael.num_threads` | -1 | threads for every stage of the solve; -1 is every core, and the mappers pass their own thread count |
| `BundleAdjustmentArael.schur_policy` | `FORCE` | eliminate the points before factorizing (`AUTO`, `FORCE`, `NEVER`) |
| `BundleAdjustmentArael.schur_grouping` | `AUTO` | combine eligible pose and camera blocks in a direct Schur solve. `OFF` keeps separate blocks |
| `BundleAdjustmentArael.schur_solve` | `FACTORIZE` | how the reduced camera system is solved (`FACTORIZE`, `ITERATIVE`, `ITERATIVE_IMPLICIT`, or `AUTO`: `FACTORIZE` below `min_num_images_iterative_cpu` or `_gpu` images, `ITERATIVE` from there) |
| `BundleAdjustmentArael.min_num_images_iterative_cpu`, `_gpu` | 1000, 1000 | image count from which `schur_solve AUTO` solves the reduced system by conjugate gradients, on the host and on a GPU; unused by the other `schur_solve` values |
| `BundleAdjustmentArael.cg_tol` | 1e-1 | conjugate-gradient tolerance: the fraction of its starting value the preconditioned residual falls to |
| `BundleAdjustmentArael.max_cg_iterations` | 200 | iteration cap of the conjugate-gradient solves |
| `BundleAdjustmentArael.ordering` | `AUTO` | elimination ordering (`AUTO`, `AMD`, `MARGINALIZE_FIRST`, `NATURAL`, `NESTED_DISSECTION`) |
| `BundleAdjustmentArael.block_supernodal`, `.envelope` | `AUTO` | the reduced system's factorization route (`AUTO`, `ALWAYS`, `NEVER`) |
| `BundleAdjustmentArael.precision` | `AUTO` | the model's scalar: `F64`, `F32`, or `AUTO`: `F32` for a solve on a GPU and `F64` on the host; see [Precision](#precision). `F32` needs a build with `ARAEL_F32` |
| `BundleAdjustmentArael.mixed_precision` | 0 | factorize the reduced system in single precision and refine each solve against the double-precision system, at most `max_refinements` (4) steps, to a relative residual of `refine_tol` (1e-10) |
| `BundleAdjustmentArael.gpu` | `NONE` | the GPU to solve on (`NONE`, `AUTO`, `CUDA`, `HIP`, `METAL`, `CPU`); see [On a GPU](#on-a-gpu) |
| `BundleAdjustmentArael.gpu_index` | 0 | the GPU of that runtime, as the runtime numbers them; unused by `AUTO` |
| `BundleAdjustmentArael.gpu_assembly` | 1 | request GPU assembly and the solver loop where supported. Set to 0 for host assembly with GPU linear solves |
| `BundleAdjustmentArael.gpu_wide` | `DEFAULT` | the scalar the GPU computes in: `F64`, or `DF32` (two single-precision numbers, about 48 bits); `DEFAULT` is `F64`, and `DF32` on Metal |
| `Mapper.ba_local_gpu` | 1 | use the selected GPU for local bundle adjustment and pose refinement if it supports the model precision. Metal keeps both on the host for f64. Set to 0 to keep both on the host for any GPU |
| `Mapper.ba_local_gauge` | `THREE_POINTS` | how local bundle adjustment holds the gauge, as `BundleAdjustmentArael.gauge` |
| `GlobalMapper.ba_arael_gpu`, `.ba_arael_gpu_index`, `.ba_arael_max_num_iterations` | `NONE`, 0, 100 | the global mapper's GPU and iteration cap |
| `GlobalMapper.ba_arael_precision` | `AUTO` | the global mapper's `BundleAdjustmentArael.precision` |
| `GlobalMapper.ba_arael_schur_grouping` | `AUTO` | grouping for the standalone `global_mapper` command (`AUTO`, `OFF`) |
| `BundleAdjustmentArael.save_dir` | empty | a directory the solves save their cases to; see [Saving a solve](#saving-a-solve) |

**Schur grouping** lets arael store a pose and its private camera
parameters in one block without changing the model. The adapter enables
the check on the CPU and GPU in both precisions. It requires forced
point elimination, direct factorization and automatic ordering. A camera
shared by several live poses prevents grouping. The solver can also
decline a layout based on block width or device cache size.

To compare against separate blocks, run the same command with
`--BundleAdjustmentArael.schur_grouping OFF`. In pycolmap, set
`options.arael.schur_grouping = pycolmap.AraelSchurGrouping.OFF`.
The incremental mapper uses this setting for local and global solves.

In pycolmap the same options are `BundleAdjustmentOptions.backend`
(`pycolmap.BundleAdjustmentBackend.ARAEL`) and
`BundleAdjustmentOptions.arael` (`pycolmap.AraelBundleAdjustmentOptions`);
for the mapper, `IncrementalPipelineOptions.ba_local_backend`,
`ba_global_backend` and `ba_arael`, which it passes to every solve
with its own iteration caps and thread count. `pycolmap.arael_available_gpus()`
lists the machine's GPUs. An arael solve returns a
`pycolmap.AraelBundleAdjustmentSummary`: iterations, costs, the
termination, the linear solver's route, what ran on the GPU, wall time
and, with a record or at log level 3, the per-phase times.

**Records.** `--BundleAdjustment.report_path <file>` appends one JSON
line per bundle adjustment of the Ceres, arael and Caspar backends: call
site, backend, problem size, iterations, termination and time. Ceres and
arael add the costs and threads; arael also the attempts that were not
accepted, what the threads and the GPU did, and where the setup time
went; Caspar its initial and final score (twice a cost), exit reason,
precision and the time of its iterations.
Each arael summary and JSON record gives the grouping decision or
first rejection reason in `grouping_status`, the number of proposed
pairs in `grouping_candidates`, the number combined in `grouped_pairs`
and the widest proposed pair in `grouping_width`. A solve with no
plan has an empty status. `gpu_reserved_bytes` includes unused space
in the device buffer pool. It is zero on host solves.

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
adjustment and the function and parameter tolerances at 0. Both leave
the gauge free on a damping floor of 1e-8 (Ceres: a trust region of at
most 1e8; arael in f32: see [Damping](#damping)), except that arael holds
it with three points in the mapper's local bundle adjustment. arael runs
every stage of a solve on the mapper's thread count; COLMAP runs Ceres on
one thread below its residual threshold.

#### Damping

The defaults of `initial_lambda` and `lambda_floor` with the
`WELL_CONDITIONED` preset:

| solve | starts from | never below |
|---|---|---|
| free gauge (global), f64 | 1e-8 | 1e-8 |
| free gauge (global), f32 | 1e-5 | 1.2e-7 |
| free gauge (global), f32 with an iterative `schur_solve` | 1e-5 | 1e-5 |
| three points held (the mapper's local), f64 | 1e-8 | 1e-12 |
| three points held (the mapper's local), f32 | 1.2e-7 | 1.2e-7 |

1.2e-7 is the f32 epsilon, the lowest damping arael uses in f32.

#### When the cost jumps

arael stops a solve with `CostJump` when the cost rises by more than 1%
right after an accepted step, for example because rounding moved a point
across a camera's projection limit. The backend logs an error. If the
state is usable it is kept and COLMAP gets `NO_CONVERGENCE`, so the
mapper goes on from it; outside the mapper, check the geometry before
using it. Otherwise COLMAP gets `FAILURE` and the reconstruction is left
as it was.

### On a GPU

With a build that has a GPU runtime (`ARAEL_GPU`):

```
colmap mapper ... --BundleAdjustmentArael.gpu AUTO
colmap bundle_adjuster ... --BundleAdjustmentArael.gpu CUDA
colmap global_mapper ... --GlobalMapper.ba_arael_gpu AUTO
```

`AUTO` solves on the machine's GPU among the build's runtimes: a
discrete GPU before an integrated one, then CUDA before HIP before
Metal. Without a GPU it solves on the host. A runtime by name solves on
that runtime's GPU number `gpu_index`; a runtime the build lacks stops
COLMAP with an error. If a selected device fails before the solver
has a result, the adapter writes the failed solve to the requested
report and raises an error. This also stops the incremental mapper.

By default a capable GPU assembles the gradient and the Hessian,
eliminates the points, factorizes the reduced camera system and runs
the solver loop. The host analyses the problem's structure once per
solve. `--BundleAdjustmentArael.gpu_assembly 0` keeps assembly on the
host and still allows GPU linear solves. An f64 GPU solve reaches
the host's result to rounding; where the cost is nearly flat, the two
can stop at different points (glass cup late in the
[benchmark](#the-five-problems-with-different-results)).

The incremental mapper requests the selected arael GPU for global
bundle adjustment. Local bundle adjustment and pose refinement during
structure-less registration also use it if the GPU can assemble the
model precision. **Metal keeps these two operations on the host for
f64 and uses the GPU for f32, its default.** The same rule applies when
`AUTO` selects Metal. The default `NONE` and `AUTO` without an available GPU
keep all three on the host.

To keep local solves on the host even on a GPU that supports the
model precision, set `Mapper.ba_local_gpu` to 0.

```
colmap mapper ... --BundleAdjustmentArael.gpu AUTO --Mapper.ba_local_gpu 0
```

A solve's summary and record say what ran on its GPU, for example
`cuda:0 NVIDIA GeForce RTX 4090 (sm_89), wide f64, assembly, solves and
loop, f32 factor, f32 system`.

- A build's first solve on a GPU compiles the GPU kernels and caches
  them on disk; that solve takes seconds longer.
- The envelope factorization and the implicit conjugate gradients run
  on the host. With a GPU, `envelope AUTO` does not take the envelope
  route; `envelope ALWAYS` and `schur_solve ITERATIVE_IMPLICIT` leave
  the GPU unused, and the log says so.
- Metal has no double precision. An f64 solve there factorizes in single
  precision and refines its steps against the double-precision system
  (`mixed_precision`, turned on for it), and the host assembles. An f32
  solve, the default there, runs on the GPU as on any other. The
  fork is not tested on a Mac. Measured on an NVIDIA GPU, the
  single-precision factorization of the mapper's reduced camera system
  often fails at the small damping a solve starts from, and each failure
  costs an attempt.

### Precision

`BundleAdjustmentArael.precision F32` solves with a single-precision
model: the intrinsics, the data and the Hessian are in f32. The poses and the
points are kept in f64, and the residuals that read them are computed in f64
with their derivatives. It takes less memory, and a GPU reduces and
factorizes in f32.

`AUTO`, the default, is `F32` for a solve on a GPU and `F64` on the host.
On a GPU it is `F64` when:

- the scene lies more than ten times its size from the origin, as with
  map coordinates: the poses of constant images and the prior positions
  are in f32, which rounds them too coarsely there. The mappers centre
  their models, except the incremental mapper with position priors;
  `bundle_adjuster` and `point_triangulator` solve in the coordinates
  they are given;
- `mixed_precision` is on, an f64 solve with an f32 factor;
- the options choose a route that leaves the GPU unused;
- the build has no single-precision model (`ARAEL_F32`).

A solve's summary and record name its precision. To solve in f64 on a
GPU:

```
colmap mapper ... --BundleAdjustmentArael.gpu AUTO --BundleAdjustmentArael.precision F64
colmap global_mapper ... --GlobalMapper.ba_arael_gpu AUTO --GlobalMapper.ba_arael_precision F64
```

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
    [--gpu none|cuda|hip|cpu] [--mixed on|off] [--schur-grouping auto|off] \
    [--threads N] [--verbose] [--rounds N]
```

Replay uses the saved grouping setting unless overridden. Older
cases without that field use `OFF`. Set `ARAEL_SCHUR_GROUPING=auto`
or `off` to override the saved setting in `replay`, `recenter --device`,
`recenter --bench` and the direct solve in `schur_bench`. The
`replay --schur-grouping` flag takes precedence.

Two more examples take a directory of saved cases. `recenter --bench`
times its global solves on CUDA, assembly on the device; `schur_bench`
solves them with the reduced system factorized and with conjugate
gradients, on the host or on CUDA. Their headers list the other modes
and the columns.

```
cargo run --release --features f32,gpu-cuda --example recenter -- --bench <dir> [f32|f64] [reps]
cargo run --release --features f32,gpu-cuda --example schur_bench -- \
    <dir> f64|f32 host|gpu [stride] [cg tol] [cg cap]
```

## Benchmark

The solver tables time the backends on the same bundle adjustment
problems. The pipeline tables run the mapper end to end with each backend.

The machine: AMD Ryzen 9 7950X3D (16 cores), 93 GB, NVIDIA GeForce RTX 4090
(driver 575.64.03, CUDA 12.9), Linux 6.8, an Ubuntu 24.04 container.

The versions: COLMAP upstream `09be323d` with this branch at `54ff7325` and
arael `d0c29276`; Ceres master `bda17cf3` with SuiteSparse 7.6, cuDSS
1.0.0.35 (NVIDIA's sparse solver) and OpenBLAS 0.3.26.

### Scenes

31 scenes from the datasets of COLMAP's reconstruction benchmark
(`benchmark/reconstruction/`), named `dataset/category/scene` as it names
them. Each scene was extracted and matched once, and every column starts
from the same matches.

| dataset | scenes | cameras |
|---|---|---|
| ETH3D DSLR (`eth3d-undistorted-legacy`) | courtyard, delivery_area, facade, bridge | ground truth |
| ETH3D rig (`eth3d-undistorted`) | terrains, delivery_area | ground truth |
| IMC 2023 | kyiv-puppet-theater, cyprus, piazza_san_marco, sagrada_familia, dioscuri, british_museum, lincoln_memorial_statue, brandenburg_gate | one per image |
| IMC 2024 | transp_obj_glass_cup, dioscuri, multi-temporal-temple-baalshamin, church, lizard | one per image |
| BlendedMVS | 5b908d3dc6ab78485f3d24a9, 5ba19a8a360c7c30c1c169df, 5bf3a82cd439231948877aed, 5bb8a49aea1cfa39f1aa7f75, 5b558a928bbfb62204e77ba2 | ground truth |
| TartanAir v2, panoramas rendered as perspective views | OldTownWinter-hard-P001, House-easy-P000, Office-hard-P006, AbandonedFactory-easy-P000, Hospital-hard-P000, Gascola-easy-P003, Ruins-hard-P000 | one per image folder (12 virtual cameras) |

"Ground truth": every image gets its ground-truth camera, shared as the
ground truth shares it. ETH3D's intrinsics stay constant, and the ETH3D rig
scenes run with their rig from the ground truth.

Four of the scenes are large: `imc2023/phototourism/brandenburg_gate`,
`imc2024/all/lizard`, `eth3d-undistorted/rig/delivery_area` and
`blended-mvs/BlendedMVS/5b558a928bbfb62204e77ba2`.

### Solver tables: the same problem for every column

The Ceres and caspar columns were run at the branch's `56a00f92`, and
`ceres-direct` on the large models at `44c42c81`, which have the same Ceres
and caspar backends.

| column | backend | threads | settings |
|---|---|---|---|
| `ceres`, `ceres-1` | Ceres | 8, 1 | |
| `ceres-gpu` | Ceres | 8 | on the GPU, with cuDSS |
| `caspar` | caspar, COLMAP's bundle adjustment on an NVIDIA GPU | 8 | f32, its default |
| `arael`, `arael-1` | arael | 8, 1 | f64 |
| `arael-f32` | arael | 8 | `precision F32` |
| `arael-gpu` | arael on the GPU | 8 | `precision F32`, which `AUTO` picks on a GPU |
| `arael-gpu-f64` | arael on the GPU | 8 | `precision F64` |
| `arael-gpu-cg-f32` | arael on the GPU | 8 | `precision F32`, `schur_solve ITERATIVE` (conjugate gradients) |

One solve runs at a time, pinned to the same 8 cores, or to one of them
with 1 thread.

The problems are 93 global bundle adjustments of the mapper, three per
scene. They come from one Ceres mapper run per scene, which writes
snapshots of its reconstruction (`--Mapper.snapshot_path`) after a
registration and its local bundle adjustment: the state the next global
bundle adjustment receives. Per scene, the first snapshot with at least 10
frames, the middle one and the last one ("early", "middle", "late"). They
have 10 to 470 images and up to 1.8 million observations.

#### Time to a target

The target of a problem is the lowest final cost of any column, each run to
its own end or 1000 iterations. A column's time is that of the mapper's
global bundle adjustment with the fewest iterations that bring the cost
within a relative tolerance of the target: the median of 5 rounds, 3 for
the four large scenes. The costs are evaluated in f64 for every column.

The tables are over 88 problems. On the other five Ceres and arael end
more than 1e-3 apart; they are listed below. `caspar` has a table of its
own, as it runs only a part of the problems.

Tolerance 1e-3, reached by every column on all 88:

| column | reached, of 88 | under 50 images [s] | 50 to 200 [s] | over 200 [s] | all [s] | `ceres` / column, geometric mean | min | max |
|---|---|---|---|---|---|---|---|---|
| `ceres-1` | 88 | 4.33 | 29.3 | 64.9 | 98.5 | 0.7 | 0.36 | 1 |
| `ceres` | 88 | 3.02 | 20.8 | 40.9 | 64.8 | 1 | | |
| `ceres-gpu` | 88 | 3.03 | 14.8 | 41.7 | 59.4 | 1.0 | 0.8 | 1.9 |
| `arael-1` | 88 | 1.78 | 7.19 | 13.6 | 22.5 | 2.1 | 0.63 | 5.8 |
| `arael` | 88 | 0.701 | 2.12 | 3.7 | 6.53 | 5.6 | 1.7 | 17 |
| `arael-f32` | 88 | 0.58 | 1.75 | 2.96 | 5.3 | 6.7 | 2 | 21 |
| `arael-gpu` | 88 | 0.27 | 0.822 | 1.17 | 2.26 | 14.2 | 2.3 | 54 |
| `arael-gpu-f64` | 88 | 0.298 | 0.858 | 1.32 | 2.48 | 12.7 | 2.1 | 48 |
| `arael-gpu-cg-f32` | 88 | 0.278 | 0.828 | 1.31 | 2.41 | 13.3 | 2.2 | 50 |

Tolerance 1e-5, the times over the 81 problems every column reaches:

| column | reached, of 88 | under 50 images [s] | 50 to 200 [s] | over 200 [s] | all [s] | `ceres` / column, geometric mean | min | max |
|---|---|---|---|---|---|---|---|---|
| `ceres-1` | 88 | 4.88 | 33 | 68.1 | 106 | 0.6 | 0.32 | 1 |
| `ceres` | 88 | 3.25 | 21.9 | 40 | 65.1 | 1 | | |
| `ceres-gpu` | 88 | 3.26 | 16 | 41.4 | 60.7 | 1.0 | 0.8 | 1.9 |
| `arael-1` | 86 | 1.68 | 7.65 | 13.7 | 23 | 2.3 | 1.1 | 12 |
| `arael` | 86 | 0.666 | 2.2 | 3.73 | 6.59 | 6.2 | 1.7 | 31 |
| `arael-f32` | 86 | 0.572 | 1.83 | 3.07 | 5.47 | 7.1 | 2 | 21 |
| `arael-gpu` | 86 | 0.261 | 0.813 | 1.1 | 2.17 | 16.2 | 2.3 | 54 |
| `arael-gpu-f64` | 86 | 0.286 | 0.846 | 1.24 | 2.37 | 14.6 | 2.1 | 48 |
| `arael-gpu-cg-f32` | 81 | 0.313 | 0.888 | 1.34 | 2.54 | 13.2 | 2.2 | 46 |

caspar runs 61 of the 88 problems: it has no adapter for the TartanAir
scenes' camera model, SIMPLE_PINHOLE, and does not refine a rig's sensor
poses. It reaches 59 of them within 1e-3, 48 within 1e-4 and 26 within
1e-5. Tolerance 1e-3, the times over those 59:

| column | reached, of 61 | under 50 images [s] | 50 to 200 [s] | over 200 [s] | all [s] | `ceres` / column, geometric mean | min | max |
|---|---|---|---|---|---|---|---|---|
| `ceres` | 61 | 2.92 | 18.6 | 31.2 | 52.7 | 1 | | |
| `ceres-gpu` | 61 | 2.93 | 12.7 | 31.7 | 47.4 | 1.1 | 0.8 | 1.9 |
| `caspar` | 59 | 1.78 | 1.52 | 1.14 | 4.44 | 5.7 | 0.051 | 54 |
| `arael` | 61 | 0.67 | 1.8 | 2.33 | 4.8 | 5.2 | 1.7 | 17 |
| `arael-gpu` | 61 | 0.262 | 0.697 | 0.777 | 1.74 | 12.5 | 2.3 | 54 |
| `arael-gpu-f64` | 61 | 0.288 | 0.719 | 0.868 | 1.87 | 11.4 | 2.1 | 48 |

#### The five problems with different results

Each column's final cost and its iterations, at most 1000 (Ceres counts the
start as one). The mapper's default limit is 50.

| problem | images | `ceres` | `caspar` | `arael` | `arael-gpu` | `arael-gpu-f64` | `arael-gpu-cg-f32` |
|---|---|---|---|---|---|---|---|
| imc2024/all/transp_obj_glass_cup, early | 10 | 295.554, 1001 | 1187.78, 14 | 306.542, 1000 | 308.343, 155 | 306.542, 1000 | 320.715, 1000 |
| imc2024/all/transp_obj_glass_cup, middle | 13 | 332.709, 1001 | 426.526, 14 | 344.329, 1000 | 347.227, 166 | 344.329, 1000 | 348.096, 141 |
| imc2024/all/transp_obj_glass_cup, late | 16 | 325.349, 1001 | 339.204, 16 | 266.409, 1000 | 267.648, 1000 | 275.546, 255 | 277.468, 448 |
| imc2023/phototourism/sagrada_familia, early | 10 | 52562.3, 1001 | 144023, 18 | 49636.9, 25 | 49637.1, 21 | 49636.9, 25 | 49649.6, 47 |
| imc2024/all/lizard, late | 470 | 1023119, 1001 | 1058421, 18 | 1021961, 76 | 1021963, 70 | 1021961, 76 | 1022068, 101 |

#### Peak memory

Over the 93 problems: the host memory a solve adds to the process, and the
GPU's memory in use during it, with the runtime's own.

| column | host, median [MB] | host, largest [MB] | GPU, median [MB] | GPU, largest [MB] |
|---|---|---|---|---|
| `ceres` | 62 | 1531 | | |
| `ceres-gpu` | 172 | 1606 | 470 | 786 |
| `caspar` | 104 | 239 | 431 | 786 |
| `arael` | 70 | 1532 | | |
| `arael-f32` | 49 | 1007 | | |
| `arael-gpu` | 149 | 755 | 524 | 1426 |
| `arael-gpu-f64` | 150 | 785 | 583 | 1896 |
| `arael-gpu-cg-f32` | 149 | 808 | 524 | 1925 |

#### Large models

One bundle adjustment of each of the three models of Inria's
[Hierarchical 3D Gaussians](https://repo-sam.inria.fr/fungraph/hierarchical-3d-gaussians/)
dataset, solved once per column with at most 50 iterations, and at most 15
for `ceres`, `ceres-gpu` and `ceres-gpu-direct`. A time with `>` is of a
solve that stopped at its limit before it converged. Ceres counts the start
as an iteration. The time is that of the whole call, with COLMAP's
preparation and the solver's setup. The models' tracks were rebuilt from the
images' observations, Small City's pixel coordinates halved to fit its
cameras, and Campus's points with fewer than two observations removed.

`-direct` factors Ceres's reduced camera system, where COLMAP picks an
iterative solver above 1000 images on the host and 4000 on a GPU. "Behind"
counts the observations that end behind their camera; the cost leaves them
out.

Example: 1,499 images, 2,718,226 observations.

| column | time [s] | iterations | cost above the lowest | largest error [px] | behind | host [GB] | GPU [GB] |
|---|---|---|---|---|---|---|---|
| `arael-gpu` | 1.0 | 5 | 0.00% | 11 | 0 | 1.5 | 2.6 |
| `arael-gpu-cg-f32` | 1.1 | 11 | 0.00% | 11 | 0 | 1.5 | 2.1 |
| `caspar` | > 1.5 | 50 | 0.05% | 11 | 2 | 0.9 | 0.9 |
| `arael-gpu-f64` | 1.8 | 6 | 0.00% | 11 | 4 | 1.5 | 3.4 |
| `arael-f32` | 5.4 | 6 | 0.00% | 11 | 0 | 2.2 | |
| `arael` | 8.6 | 6 | 0.00% | 11 | 4 | 3.2 | |
| `ceres-direct` | 29.8 | 10 | 0.00% | 11 | 0 | 3.3 | |
| `ceres` | > 90.8 | 16 | 0.00% | 11 | 0 | 2.4 | |
| `ceres-gpu` | 100.1 | 11 | 0.00% | 11 | 0 | 3.1 | 1.5 |

Small City: 5,822 images, 26,706,465 observations.

| column | time [s] | iterations | cost above the lowest | largest error [px] | behind | host [GB] | GPU [GB] |
|---|---|---|---|---|---|---|---|
| `arael-gpu-cg-f32` | 10.5 | 9 | 0.20% | 5 | 0 | 9.6 | 16.3 |
| `caspar` | > 13.8 | 50 | 0.69% | 9 | 0 | 3.9 | 5.4 |
| `arael-gpu` | 16.1 | 17 | 0.00% | 17 | 0 | 9.6 | 21.1 |
| `arael-f32` | 307.2 | 18 | 0.00% | 17 | 0 | 33.0 | |
| `arael` | 353.7 | 12 | 0.00% | 17 | 0 | 58.3 | |
| `ceres-direct` | 1172.2 | 35 | 0.00% | 17 | 0 | 24.7 | |
| `ceres` | > 1224.9 | 16 | 0.18% | 5 | 0 | 20.5 | |
| `ceres-gpu-direct` | > 2188.9 | 16 | 0.00% | 16 | 0 | 22.9 | 5.4 |
| `arael-gpu-f64` | out of memory | | | | | | |

Campus: 22,042 images, 29,521,059 observations.

| column | time [s] | iterations | cost above the lowest | largest error [px] | behind | host [GB] | GPU [GB] |
|---|---|---|---|---|---|---|---|
| `arael-gpu-cg-f32` | 13.8 | 35 | 1.92% | 64 | 138 | 11.8 | 14.3 |
| `caspar` | > 16.2 | 50 | 2.98% | 154 | 0 | 4.7 | 6.3 |
| `arael-gpu` | 20.0 | 25 | 0.00% | 17 | 152 | 11.9 | 18.4 |
| `arael-f32` | 327.1 | 35 | 0.30% | 190 | 153 | 22.9 | |
| `arael` | 368.5 | 24 | 0.01% | 17 | 161 | 35.2 | |
| `ceres` | > 669.1 | 16 | 1.35% | 15 | 4 | 25.2 | |
| `ceres-gpu-direct` | > 950.9 | 16 | 0.35% | 16 | 1 | 28.1 | 9.2 |
| `ceres-direct` | > 1007.5 | 51 | 0.35% | 16 | 1 | 32.1 | |
| `arael-gpu-f64` | out of memory | | | | | | |

### Pipeline tables: the whole mapper

The mapper from the matches to the finished model, with each backend for
its local and global bundle adjustments and its pose refinement, 8 threads
each:

| column | settings |
|---|---|
| `ceres` | `ba_global_backend` and `ba_local_backend` `CERES` |
| `arael` | the defaults: arael on the host in f64 |
| `arael-gpu` | `BundleAdjustmentArael.gpu AUTO`: global and local bundle adjustments on the GPU, in f32 but for 12 of its 22,031 solves, which `AUTO` ran in f64 |

Ten of the scenes, the four large ones and six others, with three random
seeds: 90 runs, one at a time, pinned to the same 8 cores. The `ceres` runs
are of the branch's `039a41bf`, which has the same Ceres backend. The columns
do not solve the same problems, as the mapper's path diverges after the first
solve. transp_obj_glass_cup is not among the ten: in earlier runs no
backend's model of it had a pose accuracy above 0.

Sums over the 30 runs of a column:

| | `ceres` | `arael` | `arael-gpu` |
|---|---|---|---|
| mapper [s] | 7123 | 1307 | 656 |
| bundle adjustment, global [s] | 5013 | 570 | 75 |
| bundle adjustment, local [s] | 934 | 250 | 89 |
| bundle adjustment share of the mapper | 83% | 63% | 25% |

The mapper's wall time per scene, the median of the three seeds with the
smallest and the largest where they differ:

| scene | images | `ceres` [s] | `arael` [s] | `arael-gpu` [s] |
|---|---|---|---|---|
| imc2024/all/lizard | 704 | 793 (641 to 1319) | 141 (128 to 176) | 46 (45 to 46) |
| imc2023/phototourism/brandenburg_gate | 350 | 520 (496 to 546) | 81 (80 to 82) | 50 |
| blended-mvs/BlendedMVS/5b558a928bbfb62204e77ba2 | 472 | 489 (477 to 532) | 86 (86 to 92) | 51 (50 to 52) |
| imc2023/phototourism/sagrada_familia | 90 | 190 (190 to 259) | 37 (32 to 69) | 17 (15 to 23) |
| eth3d-undistorted/rig/delivery_area | 948 | 84 (81 to 86) | 22 (22 to 23) | 19 (19 to 20) |
| eth3d-undistorted-legacy/dslr/bridge | 110 | 58 (56 to 58) | 22 | 17 (17 to 18) |
| imc2024/all/church | 110 | 34 (34 to 37) | 10 (9 to 14) | 4 |
| tartanair-v2-perspective/urban/OldTownWinter-hard-P001 | 50 panoramas | 21 | 8 | 5 |
| imc2024/all/multi-temporal-temple-baalshamin | 26 | 14 (14 to 15) | 6 (5 to 6) | 4 |
| imc2023/urban/kyiv-puppet-theater | 26 | 6 (5 to 25) | 4 | 4 |
| sum of the medians | | 2209 | 416 | 217 |

How many times longer one column took than another, from the medians:

| | geometric mean over the scenes | min | max |
|---|---|---|---|
| `ceres` / `arael` | 3.6 | 1.6 (kyiv-puppet-theater) | 6.4 (brandenburg_gate) |
| `ceres` / `arael-gpu` | 5.9 | 1.5 (kyiv-puppet-theater) | 17.4 (lizard) |
| `arael` / `arael-gpu` | 1.6 | 1.0 (kyiv-puppet-theater) | 3.1 (lizard) |

The images registered and the pose accuracy, as the area under the curve
(AUC) of the pose errors up to 5 degrees, in percent:

| scene | registered: `ceres` | `arael` | `arael-gpu` | AUC: `ceres` | `arael` | `arael-gpu` |
|---|---|---|---|---|---|---|
| imc2024/all/lizard | 677 (677 to 679) | 679 (678 to 679) | 679 | 37.3 (36.8 to 37.5) | 37.5 (36.6 to 37.5) | 37.4 (36.6 to 39.4) |
| imc2023/phototourism/brandenburg_gate | 349 | 349 | 349 | 71.7 (71.5 to 71.8) | 71.3 (71.2 to 71.4) | 71.2 (71.1 to 71.3) |
| blended-mvs/BlendedMVS/5b558a928bbfb62204e77ba2 | 472 | 472 | 472 | 96.3 (96.2 to 96.3) | 96.3 (96.1 to 96.3) | 96.2 (96.1 to 96.3) |
| imc2023/phototourism/sagrada_familia | 90 | 90 | 90 | 59.9 (59.8 to 59.9) | 59.8 (59.5 to 60.0) | 59.8 (58.6 to 59.8) |
| eth3d-undistorted/rig/delivery_area | 948 | 948 | 948 | 67.3 (66.9 to 93.4) | 69.2 (67.8 to 83.3) | 70.6 (67.8 to 83.5) |
| eth3d-undistorted-legacy/dslr/bridge | 110 | 110 | 110 | 99.5 | 99.5 | 99.5 |
| imc2024/all/church | 104 | 104 (104 to 105) | 105 (104 to 106) | 28.2 (28.0 to 28.4) | 28.1 (26.5 to 28.3) | 29.4 (28.4 to 29.8) |
| tartanair-v2-perspective/urban/OldTownWinter-hard-P001 | 50 | 50 | 50 | 99.3 | 99.3 | 99.3 |
| imc2024/all/multi-temporal-temple-baalshamin | 25 | 25 | 25 (24 to 25) | 8.0 (8.0 to 8.1) | 8.2 (8.0 to 8.3) | 8.5 (8.1 to 8.6) |
| imc2023/urban/kyiv-puppet-theater | 24 | 24 (23 to 24) | 24 (23 to 24) | 38.7 (25.6 to 41.2) | 36.9 (29.3 to 38.4) | 40.3 (28.4 to 43.4) |

On delivery_area and kyiv-puppet-theater one backend's seeds differ by up
to 27 and 16 points, more than the backends do. The median reprojection
error of a scene is the same to 0.02 px with every backend.

The peak host memory of the mapper, divided by that with Ceres on the same
run: `arael` 1.00 (geometric mean), 0.90 to 1.16; `arael-gpu` 1.02, 0.81 to
1.33.

## What the fork changes

- The backend: the model crate and its generated interface, the
  adjuster, the options, the pycolmap bindings, the tests.
- Solves on a GPU: the `ARAEL_GPU` runtimes, the GPU options of the
  incremental and the global mapper, the GPU selectors in the GUI,
  `arael_available_gpus` in pycolmap.
- Bundle adjustment records for the Ceres, arael and Caspar backends
  (`BundleAdjustment.report_path`).
- The mappers pass their thread count to every solve, and the
  incremental mapper also the record path and the backend options and
  its local bundle adjustment's gauge (`Mapper.ba_local_gauge`);
  `automatic_reconstructor` accepts every `Mapper` option.
- `global_pipeline_test`: with arael, the reproducibility check of two
  threaded runs compares them after a similarity alignment (threaded
  arael solves round differently from run to run, and a free gauge turns
  that into a similarity between the models).
- The reconstruction benchmark: the backend flag, the records and
  their summary, pass-through COLMAP arguments, peak memory,
  reprojection quantiles, bounded library thread pools, matching
  skipped on a matched database; panorama scenes take the mapper
  flags and render on the given thread count.
- A CI workflow that builds with arael and its CPU device and runs
  every test (`.github/workflows/build-arael.yml`).
- The GUI: the global mapper's backend selector; per-backend sections,
  each with its thread count, in the bundle adjustment dialog; arael's
  GPU in automatic reconstruction, which `automatic_reconstructor`
  applies to the global mapper too; hover texts for the mapper's GPU
  options.
- The refinement of an image's pose at its registration, with arael when
  it is the mapper's local backend.
- The incremental mapper on more threads, for every backend, with the
  same results: finding the tracks to complete and merge, filtering
  points by reprojection error and triangulation angle, and completing
  the tracks of an image after its local bundle adjustment. The images
  that color the points are read in the background.
- A filter for observations of a point at the camera's centre, for every
  backend: those with a depth below 1e-4 of the image's median depth.
- The incremental mapper's registration of an image, for every backend:
  the pose solver that also estimates the focal length keeps it within
  `Mapper.min_focal_length_ratio` and `Mapper.max_focal_length_ratio`
  times the larger image side (0.1 and 10), and an image whose focal
  length the registration leaves outside them is not registered and
  stays a candidate. Upstream's solver is unbounded: against a weak
  start it registers cameras with a focal length thousands of image
  sizes long, far from the scene, which the frame filter does not
  remove below 20 frames.
- A single-precision model (`BundleAdjustmentArael.precision`), in builds
  with `ARAEL_F32`, the default for solves on a GPU.
- Fixes: the automatic reconstructor dropped the log level and did not
  pass its backend to the global mapper; the structure-less
  registration's pose refinement ignored the backend; a project file
  saved an enum option (a backend, say) with the value it had at
  startup instead of its current one.
