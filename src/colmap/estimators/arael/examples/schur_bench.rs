//! Factorization against conjugate gradients on saved global solves: every
//! `stride`-th global case of a directory (save_dir cases with their
//! .solve.json) solved with the reduced system factorized and with it
//! solved by CG, on the host (8 threads) or on CUDA (assembly on the
//! device), in the f64 or the f32 model.
//!
//!   cargo run --release --features f32,gpu-cuda --example schur_bench -- \
//!       <directory> f64|f32 host|gpu [stride] [cg tol] [cg cap]
//!
//! One line per case: the images (variable and constant poses), the kept
//! (reduced) parameters, the residuals, then per method the solve time, the
//! LM attempts and the end cost, and the end cost of CG relative to the
//! factorization's. The first case is solved once more before timing.
//!
//! MIN_IMAGES=<n> skips the cases of fewer images. METHOD=factorize|cg
//! solves each case once with that method only, without the warm-up, for a
//! profiler.

#[cfg(not(all(feature = "f32", feature = "gpu-cuda")))]
fn main() {
    eprintln!("schur_bench needs --features f32,gpu-cuda");
}

#[cfg(all(feature = "f32", feature = "gpu-cuda"))]
fn main() {
    bench::main();
}

#[cfg(all(feature = "f32", feature = "gpu-cuda"))]
mod common;

#[cfg(all(feature = "f32", feature = "gpu-cuda"))]
mod bench {
    use arael::simple_lm::{
        GpuBackend, GpuDevice, LmConfig, LmProblem, SchurMethod, SchurPolicy,
        SolverReport, SparseFaer,
        SparseFaerOptions,
    };
    use arael::utils::Float;
    use colmap_arael::{BaProblem, BaProblemF32};
    use serde_json::Value;

    fn num(v: &Value, key: &str) -> f64 {
        v[key].as_f64().unwrap_or_else(|| panic!("the settings have no number `{key}`"))
    }

    fn opt(v: &Value, key: &str) -> Option<f64> {
        v[key].as_f64()
    }

    fn lm_config<T: Float>(lm: &Value) -> LmConfig<T> {
        let t = |x: f64| T::from(x).unwrap();
        let mut c = match num(lm, "preset") as u32 {
            1 => LmConfig::conservative(),
            2 => LmConfig::well_conditioned(),
            3 => LmConfig::ill_conditioned(),
            _ => LmConfig::default(),
        };
        c.max_iters = num(lm, "max_iters") as usize;
        c.min_iters = num(lm, "min_iters") as usize;
        c.patience = num(lm, "patience") as usize;
        c.num_threads = 8;
        c.abs_precision = t(num(lm, "abs_precision"));
        c.rel_precision = t(num(lm, "rel_precision"));
        c.initial_lambda = t(num(lm, "initial_lambda"));
        c.cost_threshold = t(num(lm, "cost_threshold"));
        c.lambda_floor = t(num(lm, "lambda_floor"));
        c.gradient_tolerance = opt(lm, "gradient_tolerance").map(t);
        c.parameter_tolerance = opt(lm, "parameter_tolerance").map(t);
        c.predicted_reduction_tolerance = opt(lm, "predicted_reduction_tolerance").map(t);
        c.min_diagonal = opt(lm, "min_diagonal").map(t);
        c
    }

    /// Solve time (ms), LM attempts, end cost, images, kept parameters, CG
    /// iterations summed over the solve, the linear solve's ms an attempt
    /// (on a GPU: the device attempt's), the assembly's ms an assembly.
    macro_rules! solve {
        ($model:ty, $scalar:ty, $text:expr, $cfg:expr, $options:expr) => {{
            let mut model: $model = serde_json::from_str($text).unwrap();
            let images = model.poses.len() + model.fixed_images.len() + model.rig_fixed_images.len();
            let mut solver = SparseFaer::<$scalar>::from_options($options);
            let t0 = std::time::Instant::now();
            let r = match model.solve_with(&mut solver, $cfg) {
                Ok(r) => r,
                Err(failure) => failure.into_partial().expect("the accepted steps"),
            };
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            let (kept, cg) = match &r.solver {
                Some(SolverReport::Schur(p)) => (p.kept_params, p.cg_iterations.unwrap_or(0)),
                _ => (0, 0),
            };
            let (attempt, assembly) = match r.timing.as_ref() {
                Some(t) => match t.gpu {
                    Some(g) => (
                        g.attempts.as_secs_f64() * 1e3 / g.attempt_count.max(1) as f64,
                        g.assembly.as_secs_f64() * 1e3 / g.assembly_count.max(1) as f64,
                    ),
                    None => (
                        t.linear_solve.as_secs_f64() * 1e3 / r.iterations.max(1) as f64,
                        t.assembly.as_secs_f64() * 1e3 / r.accepted_iterations.max(1) as f64,
                    ),
                },
                None => (f64::NAN, f64::NAN),
            };
            (ms, r.iterations, f64::from(r.end_cost), images, kept, cg, attempt, assembly)
        }};
    }

    macro_rules! run {
        ($model:ty, $scalar:ty, $cases:expr, $gpu:expr, $cg:expr) => {{
            let mut base = SparseFaerOptions::auto().with_policy(SchurPolicy::Force);
            if $gpu {
                base = base
                    .with_gpu(Some(GpuDevice::shared(GpuBackend::Cuda, 0)))
                    .with_gpu_assembly(true);
            }
            let factorize = base.clone().with_schur_solve(SchurMethod::Factorize);
            let iterative = base.with_schur_solve(SchurMethod::Iterative($cg));
            println!("case images kept residuals | factorize ms attempts | cg ms attempts cg_its | cg/factorize time, end cost rel diff | ms an attempt: factorize cg, ms an assembly");
            let min_images: usize = std::env::var("MIN_IMAGES").ok().map_or(0, |s| s.parse().unwrap());
            let (mut tf, mut ti) = (0.0, 0.0);
            let mut solved = 0;
            let mut first = true;
            for case in $cases.iter() {
                let text = std::fs::read_to_string(case).unwrap();
                let settings: Value = serde_json::from_str(&std::fs::read_to_string(
                    format!("{}.solve.json", case.strip_suffix(".json").unwrap())).unwrap()).unwrap();
                if min_images > 0 {
                    let model: $model = serde_json::from_str(&text).unwrap();
                    if model.poses.len() + model.fixed_images.len() + model.rig_fixed_images.len() < min_images {
                        continue;
                    }
                }
                let cfg = lm_config::<$scalar>(&settings["lm"]).with_gather_timing(true);
                let factorize = factorize.clone().with_schur_grouping(crate::common::grouping(&settings["sparse"]));
                solved += 1;
                // METHOD=factorize|cg: one method only, once, for a profiler.
                if let Ok(method) = std::env::var("METHOD") {
                    let r = if method == "cg" {
                        solve!($model, $scalar, &text, &cfg, &iterative)
                    } else {
                        solve!($model, $scalar, &text, &cfg, &factorize)
                    };
                    *(if method == "cg" { &mut ti } else { &mut tf }) += r.0;
                    println!("{} {method}: {} images, {} kept, {:.1} ms, {} attempts, {} CG iterations, end cost {:.9e}",
                        case.rsplit('/').next().unwrap(), r.3, r.4, r.0, r.1, r.5, r.2);
                    continue;
                }
                if std::mem::take(&mut first) {
                    let _ = solve!($model, $scalar, &text, &cfg, &factorize);
                    let _ = solve!($model, $scalar, &text, &cfg, &iterative);
                }
                let f = solve!($model, $scalar, &text, &cfg, &factorize);
                let i = solve!($model, $scalar, &text, &cfg, &iterative);
                tf += f.0;
                ti += i.0;
                println!("{} {} {} {} | {:.1} {} | {:.1} {} {} | {:.2} {:+.2e} | {:.2} {:.2} {:.2}",
                    case.rsplit('/').next().unwrap(), f.3, f.4, settings["record"]["residuals"],
                    f.0, f.1, i.0, i.1, i.5, i.0 / f.0, (i.2 - f.2) / f.2, f.6, i.6, f.7);
            }
            println!("TOTAL {solved} cases: factorize {tf:.0} ms, cg {ti:.0} ms");
        }};
    }

    pub fn main() {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let usage = "usage: schur_bench <directory> f64|f32 host|gpu [stride] [cg tol] [cg cap]";
        let dir = args.first().expect(usage);
        let precision = args.get(1).map(String::as_str).unwrap_or("f64");
        let gpu = args.get(2).map(String::as_str).unwrap_or("host") == "gpu";
        let stride: usize = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(1);
        let cg = arael::simple_lm::CgParams {
            tol: args.get(4).map(|s| s.parse().unwrap()).unwrap_or(1e-6),
            max_iters: args.get(5).map(|s| s.parse().unwrap()).unwrap_or(200),
            restart_every: 0,
        };
        let mut cases: Vec<String> = std::fs::read_dir(dir).expect("the directory").flatten()
            .map(|e| e.path().to_string_lossy().to_string())
            .filter(|p| p.ends_with(".json") && !p.ends_with(".solve.json"))
            .filter(|p| p.rsplit('/').next().unwrap().starts_with("global-"))
            .collect();
        cases.sort_by_key(|p| {
            let n = p.rsplit('-').next().unwrap().trim_end_matches(".json");
            n.parse::<u64>().unwrap_or(0)
        });
        let cases: Vec<String> = cases.into_iter().step_by(stride).collect();
        match precision {
            "f32" => run!(BaProblemF32, f32, cases, gpu, cg),
            _ => run!(BaProblem, f64, cases, gpu, cg),
        }
    }
}
