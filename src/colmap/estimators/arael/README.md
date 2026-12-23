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

## A cost jump during adjustment

On `CostJump` the adapter logs the error and checks the partial
parameters before writing any of them back. When they are finite
and the rotations can be normalized, COLMAP gets `NO_CONVERGENCE`
and keeps the last accepted state for further filtering. The report
records `CostJump` and the cost at that state, which can be infinite.
The adapter removes no observations. Standalone callers should check
the geometry before using it. Without a usable partial state the
adapter reports `FAILURE` and skips writeback.

## Building

```
cmake -S . -B build ...
```

`ARAEL_ENABLED` builds the backend. It is on by default, and off by
default on Windows, where the backend's build is not supported yet.
The build needs a Rust toolchain (`cargo`; the configuration stops
without one) and builds the model crate's C library, which the COLMAP
libraries link; its release build with the default options takes about
two minutes on a 16-core machine. The build fetches the arael revision
pinned in `Cargo.toml` from GitHub. COLMAP without the backend:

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
(`root-features`, which needs a cargo-arael later than 0.10.1).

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
| `BundleAdjustmentArael.initial_lambda` | preset's | initial damping |
| `BundleAdjustmentArael.gauge` | `FREE` | how the gauge is held: not at all (`FREE`, as in the Ceres backend), one frame's pose and one translation coordinate of a second held constant (`TWO_CAMS_FROM_WORLD`), or three points held constant (`THREE_POINTS`). The mapper's local bundle adjustment uses `Mapper.ba_local_gauge` |
| `BundleAdjustmentArael.lambda_floor` | preset's | the damping the solve never goes below; with a free gauge, which needs one, the Ceres backend's 1e-8, and 1e-5 for the single-precision model |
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
most 1e8), except that arael holds it with three points in the mapper's
local bundle adjustment. arael runs every stage of
a solve on the mapper's thread count; COLMAP runs Ceres on one thread
below its residual threshold.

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
can stop at different points (the glass-cup problems of the
[solver table](#solver-table-the-same-problem-for-every-column)).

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
model: the parameters, the data and the derivatives are in f32, and each
residual's value is computed in f64. It halves the model's memory, and a
GPU assembles, reduces and factorizes in f32. The result has the precision
of f32 parameters.

`AUTO`, the default, is `F32` for a solve on a GPU and `F64` on the host.
On a GPU it is `F64` when:

- the scene lies more than ten times its size from the origin, as with
  map coordinates, which f32 rounds too coarsely. The mappers centre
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

Two tables with different claims: the solver table times the backends
on the same bundle adjustment problems, and a second form of it adds
COLMAP's GPU backend, caspar; the pipeline table runs the mapper end to
end with each backend as shipped.

**Setup.** One machine: AMD Ryzen 9 7950X3D (16 cores), 93 GB, NVIDIA
GeForce RTX 4090 (driver 575.64.03, CUDA 12.9), Linux 6.8; an Ubuntu
24.04 container with COLMAP upstream `950bddb2` and this branch as of
this README, built with `ARAEL_ENABLED=ON` and `ARAEL_GPU=cuda,hip,cpu`;
Ceres 2.2.0 and SuiteSparse 7.6 from Ubuntu's packages, OpenBLAS 0.3.26,
arael 0.10.0. Each column ran separately with the settings below.

| column | backend | threads | |
|---|---|---|---|
| `ceres` | Ceres | 8 | |
| `ceres-1` | Ceres | 1 | |
| `arael` | arael | 8 | |
| `arael-1` | arael | 1 | |
| `arael-gpu` | arael | 8 | `gpu AUTO` on the RTX 4090 with local solves on the host (equivalent to `--Mapper.ba_local_gpu 0`) |

**Scenes.** 34 scenes from the datasets of COLMAP's reconstruction
benchmark (`benchmark/reconstruction/`), named `dataset/category/scene`
as it names them. Each scene was extracted and matched once per camera
setup on the machine, and every column starts from the same matches.

| dataset | scenes | camera setups |
|---|---|---|
| ETH3D DSLR (`eth3d-undistorted-legacy`) | pipes, courtyard, delivery_area, facade, bridge | ground truth, shared |
| ETH3D rig (`eth3d-undistorted`) | terrains | ground truth (twice) |
| ETH3D rig (`eth3d-undistorted`) | delivery_area | ground truth |
| IMC 2023 | bike, kyiv-puppet-theater, cyprus, piazza_san_marco, sagrada_familia, dioscuri, british_museum, lincoln_memorial_statue, brandenburg_gate | per image |
| IMC 2024 | transp_obj_glass_cup, dioscuri, multi-temporal-temple-baalshamin, church, lizard | per image |
| BlendedMVS | 5b908d3dc6ab78485f3d24a9, 5ba19a8a360c7c30c1c169df, 5bf3a82cd439231948877aed, 5bb8a49aea1cfa39f1aa7f75 | ground truth (twice) |
| BlendedMVS | 5b558a928bbfb62204e77ba2 | ground truth |
| TartanAir v2, panoramas rendered as perspective views | UrbanConstruction-easy-P000, OldTownWinter-hard-P001, House-easy-P000, Office-hard-P006, AbandonedFactory-easy-P000, Hospital-hard-P000, Gascola-easy-P003, Ruins-hard-P000 | per folder |

The camera setups are the benchmark harness's:

- per image: one camera per image (IMC);
- per folder: one camera per image folder (TartanAir's 12 virtual
  cameras);
- ground truth: every image gets its ground-truth camera, shared as the
  ground truth shares it (ETH3D, BlendedMVS); ETH3D's intrinsics stay
  constant, and the ETH3D rig scenes run with their rig from the
  ground truth;
- shared: one camera for all images (`--single_camera`). On ETH3D DSLR
  the extraction leaves out the images whose size differs from the
  first image's (facade: 11 of its 76), and the rest get their
  ground-truth cameras.

"Twice": the scene also runs in a second setup that the harness turns
into the same problem (BlendedMVS shared, terrains per folder and per
image); those runs count as more runs of it. Four of the scenes are
large: `imc2023/phototourism/brandenburg_gate`, `imc2024/all/lizard`,
`eth3d-undistorted/rig/delivery_area` and
`blended-mvs/BlendedMVS/5b558a928bbfb62204e77ba2`.

### Solver table: the same problem for every column

The problems are 81 global bundle adjustments of the mapper, three per
scene from 27 scenes: every scene except pipes, bike,
UrbanConstruction-easy-P000 and the four large ones. They come from
one Ceres mapper run per scene in its first camera setup, which writes
snapshots of its reconstruction (`--Mapper.snapshot_path`) after a
registration and its local bundle adjustment: the state the next
global bundle adjustment receives. Per scene, the first snapshot with
at least 10 frames, the middle one and the last one ("early",
"middle", "late").

Each column solves the mapper's global bundle adjustment on the
snapshot (trivial loss, focal length and extra parameters refined,
principal point fixed), timed around building the adjuster and
solving, at the fewest iterations that bring its cost within 1e-5
relative of its own converged cost; median of 5 rounds. On 77 problems
every column reaches the same result: the RMS reprojection errors agree
to 5e-6 relative. The figures below are over those 77. On the other
four, iterations to each column's converged cost and the cost:

| problem | Ceres | arael | arael on the GPU |
|---|---|---|---|
| imc2024/all/transp_obj_glass_cup, early | 1001 (at the cap), 295.554 | 1000 (at the cap), 291.477 | 1000 (at the cap), 291.475 |
| imc2024/all/transp_obj_glass_cup, middle | 1001 (at the cap), 332.709 | 1000 (at the cap), 332.565 | 1000 (at the cap), 332.565 |
| imc2024/all/transp_obj_glass_cup, late | 1001 (at the cap), 325.349 | 239, 332.145 | 215, 332.429 |
| imc2023/phototourism/sagrada_familia, early | 1001 (at the cap), 52562.3 | 1000 (at the cap), 52563.1 | 1000 (at the cap), 52563.1 |

| | ceres | ceres-1 | arael | arael-1 | arael-gpu |
|---|---|---|---|---|---|
| time to convergence, 77 problems [s] | 60.6 | 95.6 | 7.38 | 19.6 | 3.79 |
| problems converged in 1 or 2 iterations | 53 | 53 | 71 | 71 | 71 |

How many times longer one column took than another on the same
problem:

| | geometric mean | min | max |
|---|---|---|---|
| Ceres / arael, both at 8 threads | 6.7 | 1.8 | 34.0 |
| Ceres / arael, both at 1 thread | 4.2 | 1.5 | 15.5 |
| Ceres at 8 threads / arael at 1 | 3.2 | 0.68 | 19.3 |
| arael on the host / arael on the GPU | 1.8 | 0.81 | 5.9 |
| Ceres / arael on the GPU | 12.0 | 1.6 | 47.0 |

Three of the problems, each the late snapshot of its scene, time to
convergence in seconds:

| problem | frames | observations | ceres | ceres-1 | arael | arael-1 | arael-gpu |
|---|---|---|---|---|---|---|---|
| imc2023/phototourism/sagrada_familia | 90 | 599602 | 2.94 | 3.67 | 0.29 | 0.84 | 0.09 |
| imc2023/phototourism/british_museum | 170 | 750642 | 4.78 | 6.43 | 0.41 | 1.34 | 0.13 |
| tartanair-v2-perspective/infrastructure/Hospital-hard-P000 | 50 | 99530 | 0.43 | 0.85 | 0.06 | 0.12 | 0.02 |

### Solver table on the GPU: caspar

caspar is COLMAP's bundle adjustment on an NVIDIA GPU
(`CASPAR_ENABLED`), here built for the RTX 4090 with CUDA 12.9, in
single precision, its default (column `caspar`), and in double
precision (`CASPAR_USE_DOUBLE`, column `caspar-f64`). It runs 57 of the
81 problems: it has no adapter for the TartanAir scenes' camera model,
SIMPLE_PINHOLE (21 problems), and does not refine a rig's sensor poses
(the 3 problems of `eth3d-undistorted/rig/terrains`).

**Time to one target.** caspar stops at a higher cost than the other
columns. Relative to the lowest cost any column reached on a problem,
caspar's converged cost is higher by a median of 2.8e-5 in single
precision (57 times the lowest on `imc2024/all/church`, late) and 1e-13
in double precision (at most 0.14); Ceres and arael end within 1e-11 of
it on most problems, at most 2.2e-2 on the four above. Timing each column
to its own converged cost, as the solver table does, would credit
caspar for stopping early. Here every column is timed to one target per
problem, that lowest cost plus a relative tolerance, at the fewest
iterations that reach it: the median of the five timed rounds where
those rounds meet the target, otherwise the single solve at that
iteration count from the search for it. A cost 1e-4 higher in relative
terms is a reprojection RMS 5e-5 higher.

Problems that reach the target, of 57:

| tolerance | ceres, ceres-1 | arael, arael-gpu | arael-1 | caspar | caspar-f64 |
|---|---|---|---|---|---|
| 1e-5 | 53 | 55 | 55 | 22 | 51 |
| 1e-4 | 53 | 55 | 56 | 40 | 53 |
| 1e-3 | 54 | 55 | 56 | 51 | 54 |

The problems missed are the four above. Ceres misses sagrada_familia
early and the three glass-cup problems (the middle one reached at
1e-3); arael and arael-gpu miss sagrada_familia early and glass cup
late; arael-1 misses sagrada_familia early and, at 1e-5, glass cup
early.

Time over the problems every column reaches [s]:

| tolerance | problems | ceres | ceres-1 | arael | arael-1 | arael-gpu | caspar | caspar-f64 |
|---|---|---|---|---|---|---|---|---|
| 1e-5 | 22 | 26.3 | 33.1 | 2.80 | 7.68 | 1.03 | 1.44 | 2.47 |
| 1e-4 | 40 | 32.5 | 39.9 | 3.69 | 9.72 | 1.48 | 3.07 | 3.88 |
| 1e-3 | 51 | 38.0 | 46.1 | 4.79 | 12.3 | 2.05 | 4.16 | 4.40 |

Seven of the problems, the time to a tolerance of 1e-5 in seconds, and
caspar's to 1e-4 in the last column ("-": not reached within the cap
of 1000 iterations):

| problem | observations | ceres | arael | arael-gpu | caspar | caspar-f64 | caspar, 1e-4 |
|---|---|---|---|---|---|---|---|
| blended-mvs/BlendedMVS/5bb8a49aea1cfa39f1aa7f75, late | 1118781 | 5.13 | 0.58 | 0.21 | 0.24 | 0.42 | 0.21 |
| imc2023/phototourism/british_museum, late | 750642 | 4.78 | 0.41 | 0.13 | 0.10 | 0.15 | 0.10 |
| imc2023/phototourism/sagrada_familia, late | 599602 | 2.94 | 0.29 | 0.09 | 0.08 | 0.11 | 0.07 |
| imc2023/phototourism/lincoln_memorial_statue, late | 523804 | 4.20 | 0.34 | 0.10 | 0.08 | 0.19 | 0.06 |
| eth3d-undistorted-legacy/dslr/courtyard, early | 49448 | 0.14 | 0.03 | 0.02 | - | 0.69 | - |
| imc2024/all/church, early | 40870 | 0.11 | 0.02 | 0.01 | - | 1.92 | - |
| imc2023/heritage/cyprus, early | 11606 | 0.02 | 0.01 | 0.01 | - | 0.04 | 0.01 |

### Pipeline table: as shipped

The mapper run end to end with each backend on its defaults. Each
scene other than the four large ones runs in each of its camera setups
in all five columns, with two random seeds (one for pipes, bike and
UrbanConstruction-easy-P000): 76 runs per column. The four large
scenes run once, in their first camera setup, in the 8-thread columns
only: 392 runs in all. It reports what a user of each backend gets:
registered images, pose accuracy (AUC, the area under the pose-error
curve, at 0.5, 1, 5 and 10 degrees), reprojection quantiles, mapper
wall time, bundle adjustment time from the records, peak memory.

The table is labelled as shipped because its columns do not solve the
same problems: the mapper's path diverges after the first solve.

Totals over the 76 runs of every column:

| | ceres | ceres-1 | arael | arael-1 | arael-gpu |
|---|---|---|---|---|---|
| mapper [s] | 6661 | 10133 | 1738 | 3413 | 1520 |
| bundle adjustment, global [s] | 3418 | 6199 | 367 | 960 | 138 |
| bundle adjustment, local [s] | 1211 | 1749 | 283 | 661 | 281 |
| bundle adjustment share of the mapper | 69% | 78% | 37% | 47% | 28% |

`arael-gpu` solved all of its 3475 global bundle adjustments on the
GPU.

How many times longer one column took than another on the same run,
geometric mean over the runs of each camera setup: Ceres against arael
at the same thread count, and arael on the host against arael on the
GPU:

| camera setup | runs | mapper, Ceres / arael, 8 threads | mapper, Ceres / arael, 1 thread | global bundle adjustment, Ceres / arael, 8 threads | global bundle adjustment, Ceres / arael, 1 thread | mapper, host / GPU | global bundle adjustment, host / GPU |
|---|---|---|---|---|---|---|---|
| ground truth and shared (ETH3D, BlendedMVS) | 38 | 2.6 | 2.2 | 4.9 | 3.7 | 1.07 | 1.8 |
| per folder (TartanAir) | 15 | 3.2 | 2.9 | 6.5 | 5.2 | 1.02 | 1.5 |
| per image (IMC) | 23 | 3.2 | 2.6 | 7.2 | 4.7 | 1.13 | 1.8 |

Three of the scenes, mapper wall time in seconds (means over the two
seeds):

| scene | images | ceres | ceres-1 | arael | arael-1 | arael-gpu |
|---|---|---|---|---|---|---|
| imc2023/phototourism/sagrada_familia | 90 | 652 | 1120 | 63 | 129 | 48 |
| imc2023/phototourism/british_museum | 176 | 460 | 707 | 123 | 195 | 101 |
| eth3d-undistorted/rig/terrains, ground truth | 660 | 161 | 275 | 52 | 74 | 49 |

The large scenes, mapper wall time in seconds and AUC at 5 degrees:

| scene | images registered | ceres | arael | arael-gpu |
|---|---|---|---|---|
| imc2024/all/lizard | 679 of 704 | 1949 (36.4) | 304 (43.5) | 142 (43.5) |
| blended-mvs/BlendedMVS/5b558a928bbfb62204e77ba2 | 472 of 472 | 784 (95.9) | 178 (95.8) | 138 (95.8) |
| imc2023/phototourism/brandenburg_gate | 349 of 350 | 722 (71.2) | 188 (70.7) | 142 (70.7) |
| eth3d-undistorted/rig/delivery_area | 948 of 948 | 126 (66.0) | 38 (82.4) | 36 (82.4) |

arael's peak memory divided by Ceres's, per run: 0.93 (geometric
mean), 0.38 to 1.06.

Quality: the median difference in AUC at 5 degrees between the two
8-thread columns is 0.00 over their 76 runs, and both register the
same number of images on 70 of them. One run differs by more than 5
AUC points: `imc2023/urban/kyiv-puppet-theater`, seed 1, where arael
reaches 26.2 against Ceres's 37.2 (the same 24 of 26 images registered;
arael on the GPU 38.6; seed 0: 38.3 against 38.8). On
`imc2023/haiper/bike`, seed 0, both fail (AUC5 0.0); arael at 1 thread
and on the GPU reach 87.0. At 1 thread the median is 0.00, the columns
register the same number of images on 68 of the 76 runs, and only bike
differs by more than 5 AUC points. arael on the GPU and on the host:
median 0.00, the same number of images on 74 of the 76 runs.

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
