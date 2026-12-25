//! A diagnostic for the f32 model's rejected steps: a saved case is solved
//! one accepted step at a time, and after every step the cost of the state
//! the model then holds is compared with the cost the solver accepted the
//! step at (its reference for the next attempt).
//!
//!   cargo run --release --features f32 --example recenter -- <case>.json [f32|f64] [max steps]
//!   cargo run --release --features f32 --example recenter -- --sweep <directory of cases>
//!   cargo run --release --features f32 --example recenter -- --moves <case>.json [f32|f64] [steps]
//!   cargo run --release --features f32,gpu-cuda --example recenter -- --device <directory of cases>
//!   cargo run --release --features f32,gpu-cuda --example recenter -- --bench <directory of cases> [f32|f64] [reps]
//!
//! --sweep solves every case of the directory in f32 under several stopping
//! rules and in f64 for reference, on one thread, and prints per rule the
//! attempts, how the solves ended and how far their costs end above f64's.
//!
//! --moves prints what each accepted step moves: the case solved one
//! accepted step at a time, the model read after each.
//!
//! --device solves the directory's global cases in f32 with the loop on the
//! GPU, as the mapper ran them: the saved settings, the Schur complement
//! forced, assembly on the device.
//!
//! --bench times the directory's global cases on CUDA with their saved
//! settings (the Schur complement forced, assembly on the device), `reps`
//! times each (3), the first case once more before timing. A case's line
//! (cases over 500 000 residuals, every case with BENCH_ALL set): the
//! median solve time, GPU assembly time and GPU time of the attempts, the
//! LM attempts and the end cost; the TOTAL line sums the cases' medians.
//!
//! Columns per step: the damping, the attempts the step took, the accepted
//! trial's cost (the reference), the cost of the stored state by the cost
//! sweep and by the assembly, and the two gaps to the reference in parts
//! per million of the cost.

#[cfg(all(feature = "f32", feature = "gpu-cuda"))]
mod common;

#[cfg(not(feature = "f32"))]
fn main() {
    eprintln!("recenter needs the f32 model: --features f32");
}

#[cfg(feature = "f32")]
fn main() {
    probe::main();
}

#[cfg(feature = "f32")]
mod probe {
    use arael::simple_lm::{
        LambdaDriver, LambdaState, LambdaStep, LmConfig, LmProblem, LmStatus, RootProblem, SparseFaer,
        SparseFaerOptions,
    };
    use arael::quatern::quatern;
    use arael::utils::Float;
    use arael::vect::vect3;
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

    macro_rules! probe {
        ($model:ty, $scalar:ty, $text:expr, $settings:expr, $max_steps:expr) => {{
            let mut model: $model = serde_json::from_str($text).expect("the case's model");
            let base = lm_config::<$scalar>(&$settings["lm"]);

            // The whole solve, as the mapper ran it (on the host).
            {
                let mut whole: $model = serde_json::from_str($text).unwrap();
                let mut solver = SparseFaer::<$scalar>::from_options(&SparseFaerOptions::auto());
                let r = whole.solve_with(&mut solver, &base).expect("the solve");
                println!("whole solve: {} attempts, {} accepted, cost {} -> {}, {:?}",
                         r.iterations, r.accepted_iterations, r.start_cost, r.end_cost, r.status);
            }

            println!("step  lambda      attempts  reference        state after (sweep) start (assembly)   \
                      sweep-reference ppm   assembly-sweep at the start, ppm");
            let mut lambda = base.initial_lambda;
            let mut x: Vec<$scalar> = Vec::new();
            // The cost sweep's cost of the state the next solve starts from.
            RootProblem::<$scalar>::serialize(&mut model, &mut x);
            let mut state_sweep = f64::from(model.calc_cost(&x));
            for step in 0..$max_steps {
                let mut cfg = base.clone();
                cfg.initial_lambda = lambda;
                cfg.max_accepted_iters = Some(1);
                cfg.min_iters = 0;
                let mut solver = SparseFaer::<$scalar>::from_options(&SparseFaerOptions::auto());
                let r = model.solve_with(&mut solver, &cfg).expect("the solve");
                // The assembly's cost of the same state: the solve's start cost.
                let assembly = f64::from(r.start_cost);
                let assembly_ppm = 1e6 * (assembly - state_sweep) / state_sweep;
                if r.accepted_iterations == 0 {
                    println!("{step:3}   no step accepted after {} attempts ({:?}), reference {}; \
                              assembly against sweep at the start {:+.3} ppm",
                             r.iterations, r.status, r.end_cost, assembly_ppm);
                    break;
                }
                let reference = f64::from(r.end_cost);
                // The state the solve left in the model: what the next
                // attempt starts from.
                x.clear();
                RootProblem::<$scalar>::serialize(&mut model, &mut x);
                let sweep = f64::from(model.calc_cost(&x));
                println!("{step:3}   {:<10.3e}  {:8}  {:<15.9}  {:<18.9}  {:<17.9}  {:+12.3}          {:+12.3}",
                         f64::from(lambda), r.iterations, reference, sweep, assembly,
                         1e6 * (sweep - reference) / reference, assembly_ppm);
                state_sweep = sweep;
                lambda = r.final_lambda;
            }
        }};
    }

    /// What one accepted step moves: the case solved one accepted step at a
    /// time (the damping carried over), the model read after each.
    macro_rules! moves {
        ($model:ty, $scalar:ty, $text:expr, $settings:expr, $max_steps:expr) => {{
            let mut model: $model = serde_json::from_str($text).expect("the case's model");
            let base = lm_config::<$scalar>(&$settings["lm"]);
            let num = |v: &Value| v.as_f64().unwrap_or(f64::NAN);
            // (focal lengths, radial distortions, rotation quaternions,
            // translations, point positions) of the optimized entries.
            let read = |m: &$model| -> (Vec<f64>, Vec<f64>, Vec<[f64; 4]>, Vec<[f64; 3]>, Vec<[f64; 3]>) {
                let j = serde_json::to_value(m).unwrap();
                let (mut f, mut k, mut q, mut t, mut p) = (vec![], vec![], vec![], vec![], vec![]);
                for c in j["cams"]["inner"].as_array().unwrap() {
                    if c["fx"]["optimize"].as_bool() == Some(true) { f.push(num(&c["fx"]["value"])); }
                    if c["e0"]["optimize"].as_bool() == Some(true) { k.push(num(&c["e0"]["value"])); }
                }
                for pose in j["poses"]["inner"].as_array().unwrap() {
                    // World-to-rig, the inverse of the model's pose.
                    let (r, c) = (&pose["world_from_rig"]["rotation"], &pose["world_from_rig"]["translation"]);
                    let inverse = quatern::new(num(&r["t"]), vect3::new(-num(&r["v"]["x"]), -num(&r["v"]["y"]), -num(&r["v"]["z"])));
                    let moved = inverse.rotation_matrix() * vect3::new(-num(&c["x"]), -num(&c["y"]), -num(&c["z"]));
                    q.push([inverse.t, inverse.v.x, inverse.v.y, inverse.v.z]);
                    t.push([moved.x, moved.y, moved.z]);
                }
                for pt in j["points"]["inner"].as_array().unwrap() {
                    let v = &pt["pos"]["value"];
                    p.push([num(&v["x"]), num(&v["y"]), num(&v["z"])]);
                }
                (f, k, q, t, p)
            };
            let start = read(&model);
            // The whole solve as the mapper ran it, for its end state.
            {
                let mut whole: $model = serde_json::from_str($text).unwrap();
                let mut solver = SparseFaer::<$scalar>::from_options(&SparseFaerOptions::auto());
                let r = match whole.solve_with(&mut solver, &base) {
                    Ok(r) => r,
                    Err(failure) => {
                        println!("whole solve failed: {failure}");
                        failure.into_partial().expect("the accepted steps")
                    }
                };
                let end = read(&whole);
                println!("whole solve: {} attempts, {} accepted, cost {} -> {}, {:?}; focal lengths {}; radial k {}",
                         r.iterations, r.accepted_iterations, r.start_cost, r.end_cost, r.status,
                         end.0.iter().map(|v| format!("{v:.1}")).collect::<Vec<_>>().join(" "),
                         end.1.iter().map(|v| format!("{v:.4}")).collect::<Vec<_>>().join(" "));
            }
            let mut prev = read(&model);
            let mut prev_dp: Vec<[f64; 3]> = vec![];
            let mut lambda = base.initial_lambda;
            println!("step  cost          gain ppm  focal lengths            radial k               pose 1 rot change mrad  t(y,z) change  points: median move  max move   cos to previous point step");
            for step in 0..$max_steps {
                let mut cfg = base.clone();
                cfg.initial_lambda = lambda;
                cfg.max_accepted_iters = Some(1);
                cfg.min_iters = 0;
                let mut solver = SparseFaer::<$scalar>::from_options(&SparseFaerOptions::auto());
                let r = model.solve_with(&mut solver, &cfg).expect("the solve");
                if r.accepted_iterations == 0 {
                    println!("{step:4} no step accepted ({:?})", r.status);
                    break;
                }
                lambda = r.final_lambda;
                let now = read(&model);
                let gain = 1e6 * (f64::from(r.start_cost) - f64::from(r.end_cost)) / f64::from(r.start_cost);
                let dp: Vec<[f64; 3]> = now.4.iter().zip(prev.4.iter()).map(|(a, b)| [a[0] - b[0], a[1] - b[1], a[2] - b[2]]).collect();
                let mut moved: Vec<f64> = dp.iter().map(|d| (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()).collect();
                moved.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let dot = |a: &[[f64; 3]], b: &[[f64; 3]]| a.iter().zip(b).map(|(x, y)| x[0] * y[0] + x[1] * y[1] + x[2] * y[2]).sum::<f64>();
                let cos = if prev_dp.is_empty() { f64::NAN } else { dot(&dp, &prev_dp) / (dot(&dp, &dp) * dot(&prev_dp, &prev_dp)).sqrt() };
                let qd = |a: &[f64; 4], b: &[f64; 4]| 2e3 * ((a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2) + (a[3] - b[3]).powi(2)).sqrt();
                let rot = now.2.iter().zip(prev.2.iter()).map(|(a, b)| qd(a, b)).fold(0.0, f64::max);
                let tr = now.3.iter().zip(prev.3.iter()).map(|(a, b)| ((a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()).fold(0.0, f64::max);
                if step < 5 || step % 10 == 9 || step + 1 == $max_steps || std::env::var_os("MOVES_ALL").is_some() {
                    println!("{step:4}  {:<12.6}  {gain:8.2}  {:<23}  {:<21}  {rot:10.4}            {tr:10.2e}     {:10.2e}          {:9.2e}  {cos:6.3}",
                             f64::from(r.end_cost),
                             now.0.iter().map(|v| format!("{v:.2}")).collect::<Vec<_>>().join(" "),
                             now.1.iter().map(|v| format!("{v:.5}")).collect::<Vec<_>>().join(" "),
                             moved[moved.len() / 2], moved[moved.len() - 1]);
                }
                // With MOVES_RESIDUALS: the cost and the largest residuals at
                // the state after the step (calc_cost, and the Jacobian's
                // rows, robustified by sqrt(rho')).
                if std::env::var_os("MOVES_RESIDUALS").is_some() {
                    use arael::model::Model;
                    let mut p: Vec<$scalar> = Vec::new();
                    model.serialize_params(&mut p);
                    let cost = LmProblem::<$scalar>::calc_cost(&mut model, &p);
                    // Depth of every point in the first pose's camera (f64,
                    // from the read-back values): the two closest to zero.
                    let q = now.2[0];
                    let t = now.3[0];
                    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
                    let row2 = [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)];
                    let mut depths: Vec<(f64, usize)> = now.4.iter().enumerate()
                        .map(|(i, pt)| (row2[0] * pt[0] + row2[1] * pt[1] + row2[2] * pt[2] + t[2], i)).collect();
                    depths.sort_by(|a, b| a.0.abs().partial_cmp(&b.0.abs()).unwrap());
                    println!("      calc_cost {}; depths closest to zero: {}", f64::from(cost),
                             depths.iter().take(2).map(|d| format!("point {} {:.3e}", d.1, d.0)).collect::<Vec<_>>().join(", "));
                }
                prev_dp = dp;
                prev = now;
            }
            let end = read(&model);
            println!("over the steps: focal lengths {} -> {}; radial k {} -> {}",
                     start.0.iter().map(|v| format!("{v:.1}")).collect::<Vec<_>>().join(" "),
                     end.0.iter().map(|v| format!("{v:.1}")).collect::<Vec<_>>().join(" "),
                     start.1.iter().map(|v| format!("{v:.4}")).collect::<Vec<_>>().join(" "),
                     end.1.iter().map(|v| format!("{v:.4}")).collect::<Vec<_>>().join(" "));
        }};
    }

    /// A driver that ends the solve at a rejected step in the cost's noise,
    /// `rel` of the cost. `both`: the step misses the reference by less than
    /// the noise and its predicted gain is below it too (the form of
    /// arael's own rule at 16 epsilon); otherwise either is enough.
    #[derive(Clone)]
    struct StopInNoise {
        inner: Box<dyn LambdaDriver<f32>>,
        rel: f32,
        both: bool,
    }

    impl LambdaDriver<f32> for StopInNoise {
        fn start(&mut self, config: &LmConfig<f32>, state: &LambdaState<f32>) -> f32 {
            self.inner.start(config, state)
        }
        fn accepted(&mut self, step: &LambdaStep<f32>) -> Option<f32> {
            self.inner.accepted(step)
        }
        fn rejected(&mut self, step: &LambdaStep<f32>) -> Option<f32> {
            let noise = self.rel * step.cost.abs();
            let miss = (step.new_cost - step.cost).abs() < noise;
            let predicted = step.predicted_reduction() < noise;
            if step.new_cost.is_finite() && (if self.both { miss && predicted } else { miss || predicted }) {
                return None;
            }
            self.inner.rejected(step)
        }
        fn factorization_failed(&mut self, lambda: f32, state: &LambdaState<f32>) -> Option<f32> {
            self.inner.factorization_failed(lambda, state)
        }
    }

    fn sweep(dir: &str) {
        let mut cases: Vec<String> = std::fs::read_dir(dir).expect("the directory").flatten()
            .map(|e| e.path().to_string_lossy().to_string())
            .filter(|p| p.ends_with(".json") && !p.ends_with(".solve.json"))
            .collect();
        cases.sort();
        // (name, rel_precision, stop at a rejection in the noise: its size
        // in epsilons of the cost, and whether miss and prediction must
        // both be inside it)
        // The last element, the state rule: the solve ends when the cost
        // of the parameters it stands on fell by less than `rel` of it
        // from one linearization to the next (an observer here, which
        // sees that cost with the linearization's first attempt, so the
        // rule costs one attempt more than it would in the solver).
        let rules: [(&str, f32, Option<(f32, bool)>, bool); 4] = [
            ("as run", 1e-6, None, false),
            ("state rule", 1e-6, None, true),
            ("rel 1e-5", 1e-5, None, false),
            ("rel 1e-5, state rule", 1e-5, None, true),
        ];
        #[derive(Default, Clone)]
        struct Tally { attempts: usize, accepted: usize, converged: usize, ceiling: usize, other: usize, above: Vec<f64> }
        let mut tallies = vec![Tally::default(); rules.len()];
        let mut f64_attempts = 0usize;
        let mut exhausted_in_mapper = 0usize;
        for case in &cases {
            let text = std::fs::read_to_string(case).unwrap();
            let settings: Value = serde_json::from_str(&std::fs::read_to_string(
                format!("{}.solve.json", case.strip_suffix(".json").unwrap())).unwrap()).unwrap();
            if settings["record"]["termination"].as_str().is_some_and(|t| t.contains("exhaust")) {
                exhausted_in_mapper += 1;
            }
            // f64 from the same start, to its own convergence: the cost to reach.
            let reference = {
                let mut model: BaProblem = serde_json::from_str(&text).unwrap();
                let mut cfg = lm_config::<f64>(&settings["lm"]);
                cfg.num_threads = 1;
                cfg.lambda_floor = 1e-12;
                let mut solver = SparseFaer::<f64>::from_options(&SparseFaerOptions::auto());
                let r = model.solve_with(&mut solver, &cfg).expect("the f64 solve");
                f64_attempts += r.iterations;
                r.end_cost
            };
            for (k, (_, rel, noise, state_rule)) in rules.iter().enumerate() {
                let mut model: BaProblemF32 = serde_json::from_str(&text).unwrap();
                let mut cfg = lm_config::<f32>(&settings["lm"]);
                cfg.num_threads = 1;
                cfg.rel_precision = *rel;
                if let Some((noise, both)) = noise {
                    cfg.driver = Box::new(StopInNoise { inner: cfg.driver.clone(), rel: *noise, both: *both });
                }
                if *state_rule {
                    let rel = *rel;
                    let mut stood_at: Option<f32> = None;
                    cfg.observer = Some(Box::new(move |it: &arael::simple_lm::LmIter<'_, f32>| {
                        // The first attempt of a linearization: `cost` is
                        // that of the parameters it was made at.
                        if it.inner == 0 {
                            if stood_at.is_some_and(|before| before - it.cost < rel * before) {
                                return std::ops::ControlFlow::Break(());
                            }
                            stood_at = Some(it.cost);
                        }
                        std::ops::ControlFlow::Continue(())
                    }));
                }
                let mut solver = SparseFaer::<f32>::from_options(&SparseFaerOptions::auto());
                let r = model.solve_with(&mut solver, &cfg).expect("the f32 solve");
                let t = &mut tallies[k];
                t.attempts += r.iterations;
                t.accepted += r.accepted_iterations;
                match r.status {
                    LmStatus::LambdaCeiling => t.ceiling += 1,
                    LmStatus::Converged | LmStatus::GradientTolerance => t.converged += 1,
                    LmStatus::ObserverTerminated if *state_rule => t.converged += 1,
                    _ => t.other += 1,
                }
                t.above.push(1e6 * (f64::from(r.end_cost) - reference) / reference);
            }
        }
        println!("{} cases ({} ended with the damping exhausted in the mapper); f64 from the same starts: {} attempts",
                 cases.len(), exhausted_in_mapper, f64_attempts);
        println!("{:36} attempts  accepted  converged  at the ceiling  other | end cost above f64's, ppm: median  90%  max",
                 "f32 rule");
        for ((name, _, _, _), t) in rules.iter().zip(tallies.iter_mut()) {
            t.above.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let q = |f: f64| t.above[((t.above.len() - 1) as f64 * f) as usize];
            println!("{name:36} {:8}  {:8}  {:9}  {:14}  {:5} | {:33.1} {:6.1} {:8.1}",
                     t.attempts, t.accepted, t.converged, t.ceiling, t.other, q(0.5), q(0.9), q(1.0));
        }
    }

    /// The global cases of `dir` in f32 with the loop on the GPU, as the
    /// mapper ran them: the saved settings, the Schur complement forced,
    /// assembly on the device.
    #[cfg(feature = "gpu-cuda")]
    fn device(dir: &str) {
        use arael::simple_lm::{GpuBackend, GpuDevice, SchurPolicy};
        let mut cases: Vec<String> = std::fs::read_dir(dir).expect("the directory").flatten()
            .map(|e| e.path().to_string_lossy().to_string())
            .filter(|p| p.ends_with(".json") && !p.ends_with(".solve.json"))
            .filter(|p| p.rsplit('/').next().unwrap().starts_with("global-"))
            .collect();
        cases.sort();
        let (mut attempts, mut accepted, mut ceiling, mut converged, mut other) = (0, 0, 0, 0, 0);
        let (mut mapper_attempts, mut mapper_exhausted) = (0, 0);
        for case in &cases {
            let text = std::fs::read_to_string(case).unwrap();
            let settings: Value = serde_json::from_str(&std::fs::read_to_string(
                format!("{}.solve.json", case.strip_suffix(".json").unwrap())).unwrap()).unwrap();
            let record = &settings["record"];
            let exhausted = record["termination"].as_str().is_some_and(|t| t.contains("exhaust"));
            mapper_exhausted += usize::from(exhausted);
            mapper_attempts += num(record, "iterations") as usize;
            let mut model: BaProblemF32 = serde_json::from_str(&text).unwrap();
            let cfg = lm_config::<f32>(&settings["lm"]);
            let options = SparseFaerOptions::auto()
                .with_policy(SchurPolicy::Force)
                .with_schur_grouping(crate::common::grouping(&settings["sparse"]))
                .with_gpu(Some(GpuDevice::shared(GpuBackend::Cuda, 0)))
                .with_gpu_assembly(true);
            let mut solver = SparseFaer::<f32>::from_options(&options);
            let r = match model.solve_with(&mut solver, &cfg) {
                Ok(r) => r,
                Err(failure) => {
                    println!("{}: failed: {failure}", case.rsplit('/').next().unwrap());
                    failure.into_partial().expect("the accepted steps")
                }
            };
            attempts += r.iterations;
            accepted += r.accepted_iterations;
            match r.status {
                LmStatus::LambdaCeiling => ceiling += 1,
                LmStatus::Converged | LmStatus::GradientTolerance => converged += 1,
                _ => other += 1,
            }
            if exhausted || r.status == LmStatus::LambdaCeiling {
                println!("{}: the mapper {} attempts, {}; here {} attempts, {} accepted, {:?}, cost {} -> {} ({})",
                         case.rsplit('/').next().unwrap(), record["iterations"], record["termination"],
                         r.iterations, r.accepted_iterations, r.status, r.start_cost, r.end_cost,
                         r.gpu.map_or("no GPU".to_string(), |g| format!("{:?}", g.work)));
            }
        }
        println!("{} global cases: the mapper {mapper_attempts} attempts, {mapper_exhausted} with the damping exhausted; \
                  here {attempts} attempts, {accepted} accepted, {converged} converged, {ceiling} at the ceiling, {other} other",
                 cases.len());
    }

    /// Replay benchmark: the global cases of `dir` solved on CUDA as the
    /// mapper ran them (the Schur complement forced, assembly on the
    /// device), each `reps` times after one warm-up solve, in the model
    /// `$model`. Per case and in total: the median solve time, the median
    /// GPU assembly and attempt times, the end cost.
    #[cfg(feature = "gpu-cuda")]
    macro_rules! bench {
        ($model:ty, $scalar:ty, $dir:expr, $reps:expr) => {{
            use arael::simple_lm::{GpuBackend, GpuDevice, SchurPolicy};
            let mut cases: Vec<String> = std::fs::read_dir($dir).expect("the directory").flatten()
                .map(|e| e.path().to_string_lossy().to_string())
                .filter(|p| p.ends_with(".json") && !p.ends_with(".solve.json"))
                .filter(|p| p.rsplit('/').next().unwrap().starts_with("global-"))
                .collect();
            cases.sort_by_key(|p| {
                let n = p.rsplit('-').next().unwrap().trim_end_matches(".json");
                n.parse::<u64>().unwrap_or(0)
            });
            let median = |mut v: Vec<f64>| { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] };
            let options = SparseFaerOptions::auto()
                .with_policy(SchurPolicy::Force)
                .with_gpu(Some(GpuDevice::shared(GpuBackend::Cuda, 0)))
                .with_gpu_assembly(true);
            let (mut total, mut total_asm, mut total_att, mut total_its) = (0.0, 0.0, 0.0, 0usize);
            println!("case residuals attempts | solve ms, assembly ms (count), attempts ms (count) | end cost");
            for (k, case) in cases.iter().enumerate() {
                let text = std::fs::read_to_string(case).unwrap();
                let settings: Value = serde_json::from_str(&std::fs::read_to_string(
                    format!("{}.solve.json", case.strip_suffix(".json").unwrap())).unwrap()).unwrap();
                let cfg = lm_config::<$scalar>(&settings["lm"]).with_gather_timing(true);
                let options = options.clone().with_schur_grouping(crate::common::grouping(&settings["sparse"]));
                let (mut solve, mut asm, mut att) = (vec![], vec![], vec![]);
                let (mut its, mut asm_n, mut att_n, mut end) = (0, 0, 0, f64::NAN);
                for rep in 0..$reps + usize::from(k == 0) {
                    let mut model: $model = serde_json::from_str(&text).unwrap();
                    let mut solver = SparseFaer::<$scalar>::from_options(&options);
                    let t0 = std::time::Instant::now();
                    let r = match model.solve_with(&mut solver, &cfg) {
                        Ok(r) => r,
                        Err(failure) => failure.into_partial().expect("the accepted steps"),
                    };
                    let dt = t0.elapsed().as_secs_f64() * 1e3;
                    if k == 0 && rep == 0 {
                        continue; // warm-up: the device, the kernels
                    }
                    let g = r.timing.as_ref().and_then(|t| t.gpu).unwrap_or_default();
                    solve.push(dt);
                    asm.push(g.assembly.as_secs_f64() * 1e3);
                    att.push(g.attempts.as_secs_f64() * 1e3);
                    its = r.iterations;
                    asm_n = g.assembly_count;
                    att_n = g.attempt_count;
                    end = f64::from(r.end_cost);
                }
                let (s, a, t) = (median(solve), median(asm), median(att));
                total += s;
                total_asm += a;
                total_att += t;
                total_its += its;
                if std::env::var_os("BENCH_ALL").is_some() || num(&settings["record"], "residuals") > 500_000.0 {
                    println!("{} {} {its} | {s:.2}, {a:.2} ({asm_n}), {t:.2} ({att_n}) | {end:.6e}",
                             case.rsplit('/').next().unwrap(), settings["record"]["residuals"]);
                }
            }
            println!("TOTAL {} cases, {total_its} attempts: solve {total:.1} ms, GPU assembly {total_asm:.1} ms, GPU attempts {total_att:.1} ms",
                     cases.len());
        }};
    }

    pub fn main() {
        let args: Vec<String> = std::env::args().skip(1).collect();
        #[cfg(feature = "gpu-cuda")]
        if args.first().map(String::as_str) == Some("--bench") {
            let dir = args.get(1).expect("usage: recenter --bench <directory of cases> [f32|f64] [reps]");
            let reps: usize = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(3);
            match args.get(2).map(String::as_str).unwrap_or("f32") {
                "f64" => bench!(BaProblem, f64, dir, reps),
                _ => bench!(BaProblemF32, f32, dir, reps),
            }
            return;
        }
        if args.first().map(String::as_str) == Some("--sweep") {
            return sweep(args.get(1).expect("usage: recenter --sweep <directory of cases>"));
        }
        if args.first().map(String::as_str) == Some("--moves") {
            let case = args.get(1).expect("usage: recenter --moves <case>.json [f32|f64] [steps]");
            let text = std::fs::read_to_string(case).unwrap();
            let settings: Value = serde_json::from_str(&std::fs::read_to_string(
                format!("{}.solve.json", case.strip_suffix(".json").unwrap())).unwrap()).unwrap();
            let steps: usize = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(150);
            match args.get(2).map(String::as_str).unwrap_or("f64") {
                "f32" => moves!(BaProblemF32, f32, &text, settings, steps),
                _ => moves!(BaProblem, f64, &text, settings, steps),
            }
            return;
        }
        #[cfg(feature = "gpu-cuda")]
        if args.first().map(String::as_str) == Some("--device") {
            return device(args.get(1).expect("usage: recenter --device <directory of cases>"));
        }
        let case = args.first().expect("usage: recenter <case>.json [f32|f64] [max steps]");
        let precision = args.get(1).map(String::as_str).unwrap_or("f32");
        let max_steps: usize = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(40);
        let text = std::fs::read_to_string(case).unwrap_or_else(|e| panic!("{case}: {e}"));
        let settings_path = format!("{}.solve.json", case.strip_suffix(".json").unwrap_or(case));
        let settings: Value = serde_json::from_str(&std::fs::read_to_string(&settings_path)
            .unwrap_or_else(|e| panic!("{settings_path}: {e}"))).unwrap();
        println!("{case}: {precision}, the mapper's record: {}", settings["record"]["termination"]);
        match precision {
            "f32" => probe!(BaProblemF32, f32, &text, settings, max_steps),
            "f64" => probe!(BaProblem, f64, &text, settings, max_steps),
            other => panic!("precision `{other}`: f32 or f64"),
        }
    }
}
