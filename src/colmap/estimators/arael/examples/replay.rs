//! Replays a case a COLMAP solve saved (BundleAdjustmentArael.save_dir):
//! loads the model saved before the solve, solves it with the settings
//! saved beside it (`<case>.solve.json`) or with overrides, and counts the
//! attempts: accepted, not factorized, rejected.
//!
//! ```text
//! cargo run --release --features gpu-cuda --example replay -- <case>.json [options]
//!   --gpu none|cuda|hip|cpu    the GPU (default: the case's)
//!   --wide default|f64|df32    the GPU's wide scalar (default: the case's)
//!   --mixed on|off             mixed precision (default: the case's)
//!   --schur-grouping auto|off  group compatible blocks (default: the case's)
//!   --initial-lambda X         LM's starting damping
//!   --max-iters N              LM's attempt cap
//!   --threads N                threads
//!   --verbose                  arael's per-attempt trace on stderr
//!   --rounds N                 solve N times in one process (the GPU stays
//!                              open) and print each phase's median time over
//!                              the rounds after the first
//! ```

mod common;

use std::ops::ControlFlow;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arael::simple_lm::{
    BlockSupernodalMode, CgParams, EnvelopeMode, GpuBackend, GpuDevice, GpuStaging, GpuWide, LmConfig,
    LmIter, LmProblem, MixedPrecision, SchurGrouping, SchurPolicy, SolveOrdering, SparseFaer, SparseFaerOptions,
};
use colmap_arael::BaProblem;
use serde_json::Value;

/// The command line's overrides of the saved settings.
#[derive(Default)]
struct Overrides {
    gpu: Option<String>,
    wide: Option<String>,
    mixed: Option<bool>,
    grouping: Option<SchurGrouping>,
    initial_lambda: Option<f64>,
    max_iters: Option<usize>,
    threads: Option<usize>,
    verbose: bool,
    rounds: usize,
}

fn parse_args() -> (String, Overrides) {
    let mut args = std::env::args().skip(1);
    let mut case = None;
    let mut o = Overrides::default();
    let usage = || -> ! {
        eprintln!("usage: replay <case>.json [--gpu none|cuda|hip|cpu] [--wide default|f64|df32] [--mixed on|off] [--schur-grouping auto|off] [--initial-lambda X] [--max-iters N] [--threads N] [--verbose] [--rounds N]");
        std::process::exit(2)
    };
    while let Some(a) = args.next() {
        let mut value = || args.next().unwrap_or_else(|| usage());
        match a.as_str() {
            "--gpu" => o.gpu = Some(value()),
            "--wide" => o.wide = Some(value()),
            "--mixed" => o.mixed = Some(value() == "on"),
            "--schur-grouping" => o.grouping = Some(match value().as_str() {
                "auto" => SchurGrouping::Auto,
                "off" => SchurGrouping::Off,
                _ => usage(),
            }),
            "--initial-lambda" => o.initial_lambda = Some(value().parse().unwrap_or_else(|_| usage())),
            "--max-iters" => o.max_iters = Some(value().parse().unwrap_or_else(|_| usage())),
            "--threads" => o.threads = Some(value().parse().unwrap_or_else(|_| usage())),
            "--verbose" => o.verbose = true,
            "--rounds" => o.rounds = value().parse().unwrap_or_else(|_| usage()),
            _ if case.is_none() && !a.starts_with("--") => case = Some(a),
            _ => usage(),
        }
    }
    (case.unwrap_or_else(|| usage()), o)
}

fn num(v: &Value, key: &str) -> f64 {
    v[key].as_f64().unwrap_or_else(|| panic!("the settings have no number `{key}`"))
}

fn opt(v: &Value, key: &str) -> Option<f64> {
    v[key].as_f64()
}

/// The saved LM settings as a config, as the C interface builds one: the
/// preset's, then every saved field over it.
fn lm_config(lm: &Value, o: &Overrides) -> LmConfig<f64> {
    let mut c = match num(lm, "preset") as u32 {
        1 => LmConfig::conservative(),
        2 => LmConfig::well_conditioned(),
        3 => LmConfig::ill_conditioned(),
        _ => LmConfig::default(),
    };
    c.max_iters = o.max_iters.unwrap_or(num(lm, "max_iters") as usize);
    c.min_iters = num(lm, "min_iters") as usize;
    c.patience = num(lm, "patience") as usize;
    c.num_threads = o.threads.unwrap_or(num(lm, "num_threads") as usize);
    c.assembly_threads = opt(lm, "assembly_threads").map(|n| n as usize);
    c.max_accepted_iters = opt(lm, "max_accepted_iters").map(|n| n as usize);
    c.abs_precision = num(lm, "abs_precision");
    c.rel_precision = num(lm, "rel_precision");
    c.initial_lambda = o.initial_lambda.unwrap_or(num(lm, "initial_lambda"));
    c.cost_threshold = num(lm, "cost_threshold");
    c.lambda_floor = num(lm, "lambda_floor");
    c.gradient_tolerance = opt(lm, "gradient_tolerance");
    c.parameter_tolerance = opt(lm, "parameter_tolerance");
    c.predicted_reduction_tolerance = opt(lm, "predicted_reduction_tolerance");
    c.min_diagonal = opt(lm, "min_diagonal");
    c.time_limit = opt(lm, "time_limit_seconds").map(std::time::Duration::from_secs_f64);
    c.verbose = o.verbose;
    c.gather_timing = true;
    c
}

/// The saved sparse settings, as the C interface turns them into options.
fn sparse_options(s: &Value, o: &Overrides) -> SparseFaerOptions {
    let tag = |key: &str| num(s, key) as u32;
    let flag = |key: &str| s[key].as_bool().unwrap_or_else(|| panic!("the settings have no flag `{key}`"));
    let policy = match tag("schur") {
        0 => SchurPolicy::Auto { flop_margin: num(s, "flop_margin"), obvious_flop_ratio: num(s, "obvious_flop_ratio") },
        1 => SchurPolicy::Force,
        _ => SchurPolicy::Never,
    };
    let ordering = match tag("ordering") {
        1 => SolveOrdering::Amd,
        2 => SolveOrdering::MarginalizeFirst,
        3 => SolveOrdering::Natural,
        4 => SolveOrdering::NestedDissection,
        _ => SolveOrdering::Auto,
    };
    let mode = |key: &str| match tag(key) {
        1 => (EnvelopeMode::Always, BlockSupernodalMode::Always),
        2 => (EnvelopeMode::Never, BlockSupernodalMode::Never),
        _ => (EnvelopeMode::Auto, BlockSupernodalMode::Auto),
    };
    let backend = match o.gpu.as_deref() {
        Some("none") => None,
        Some("cuda") => Some(GpuBackend::Cuda),
        Some("hip") => Some(GpuBackend::Hip),
        Some("cpu") => Some(GpuBackend::Cpu),
        Some(g) => panic!("unknown GPU `{g}`"),
        None => match tag("gpu") {
            1 => Some(GpuBackend::Cuda),
            2 => Some(GpuBackend::Hip),
            3 => Some(GpuBackend::Cpu),
            4 => Some(GpuBackend::Metal),
            _ => None,
        },
    };
    let wide = match o.wide.as_deref() {
        Some("f64") => Some(GpuWide::F64),
        Some("df32") => Some(GpuWide::Df32),
        Some("default") => None,
        Some(w) => panic!("unknown wide scalar `{w}`"),
        None => match tag("gpu_wide") {
            0 => Some(GpuWide::F64),
            1 => Some(GpuWide::Df32),
            _ => None,
        },
    };
    let gpu = backend.map(|b| {
        let g = GpuDevice::shared(b, num(s, "gpu_index") as usize);
        let g = match wide {
            Some(w) => g.with_wide(w),
            None => g,
        };
        g.with_staging(if tag("gpu_staging") == 1 { GpuStaging::Pageable } else { GpuStaging::Pinned })
    });
    let batch = num(s, "block_supernodal_batch");
    let width = num(s, "envelope_panel_width") as usize;
    let opts = SparseFaerOptions::auto()
        .with_policy(policy)
        .with_schur_grouping(o.grouping.unwrap_or_else(|| common::grouping(s)))
        .with_ordering(ordering)
        .with_envelope_schur(mode("envelope").0)
        .with_envelope_panel_width((width > 0).then_some(width))
        .with_scalar_supernodal(flag("supernodal"))
        .with_narrow_band(flag("narrow_band"))
        .with_block_supernodal(mode("block_supernodal").1)
        .with_block_supernodal_batching((batch > 0.0).then_some(batch))
        .with_block_supernodal_memory_lean(flag("block_supernodal_memory_lean"))
        .with_mixed_precision(o.mixed.unwrap_or(flag("mixed_precision")).then(|| MixedPrecision {
            max_refinements: num(s, "max_refinements") as usize,
            tol: num(s, "refine_tol"),
        }))
        .with_gpu(gpu)
        .with_gpu_assembly(flag("gpu_assembly"));
    let cg = CgParams {
        tol: num(s, "cg_tol"),
        max_iters: num(s, "cg_max_iters") as usize,
        restart_every: num(s, "cg_restart_every") as usize,
    };
    match tag("schur_solve") {
        1 => opts.with_iterative_schur(cg),
        2 => opts.with_implicit_schur(cg),
        _ => opts,
    }
}

/// Attempts counted by the solve's observer: accepted, not factorized,
/// rejected.
#[derive(Clone, Default)]
struct Attempts(Arc<[AtomicUsize; 3]>);

impl Attempts {
    fn observer(&self) -> impl FnMut(&LmIter<'_, f64>) -> ControlFlow<()> + Clone + 'static {
        let counts = self.0.clone();
        move |it: &LmIter<'_, f64>| {
            let k = if it.accepted { 0 } else if it.factorization_failed { 1 } else { 2 };
            counts[k].fetch_add(1, Ordering::Relaxed);
            ControlFlow::Continue(())
        }
    }
    fn get(&self) -> [usize; 3] {
        [0, 1, 2].map(|k| self.0[k].load(Ordering::Relaxed))
    }
}

/// The median of `v`.
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// `--rounds`: the case solved `o.rounds` times, each phase's median time
/// over the rounds after the first.
fn rounds(case: &str, settings: &Value, o: &Overrides) {
    let text = std::fs::read_to_string(case).unwrap_or_else(|e| panic!("{case}: {e}"));
    // name -> per round ms
    let mut phases: Vec<(String, Vec<f64>)> = Vec::new();
    let book = |phases: &mut Vec<(String, Vec<f64>)>, name: &str, ms: f64, round: usize| {
        if round == 0 {
            return;
        }
        match phases.iter_mut().find(|(n, _)| n == name) {
            Some((_, v)) => v.push(ms),
            None => phases.push((name.to_string(), vec![ms])),
        }
    };
    for round in 0..o.rounds {
        let t0 = std::time::Instant::now();
        let mut model: BaProblem = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{case}: {e}"));
        let load = t0.elapsed().as_secs_f64() * 1e3;
        let cfg = lm_config(&settings["lm"], o);
        let opts = sparse_options(&settings["sparse"], o);
        let t1 = std::time::Instant::now();
        let mut solver = SparseFaer::<f64>::from_options(&opts);
        let made = t1.elapsed().as_secs_f64() * 1e3;
        let t2 = std::time::Instant::now();
        let r = model.solve_with(&mut solver, &cfg).unwrap_or_else(|e| panic!("the solve failed: {e}"));
        let wall = t2.elapsed().as_secs_f64() * 1e3;
        let t3 = std::time::Instant::now();
        drop(solver);
        let dropped = t3.elapsed().as_secs_f64() * 1e3;
        let t = r.timing.as_ref().expect("timing gathered");
        if round == 0 {
            println!("round 0: load {load:.1} ms, solve {wall:.1} ms, total {:.1} ms, {} iterations", t.total.as_secs_f64() * 1e3, r.iterations);
        }
        book(&mut phases, "load (json, not a solve's)", load, round);
        book(&mut phases, "solver from options", made, round);
        book(&mut phases, "solve_with wall", wall, round);
        book(&mut phases, "  timing.total", t.total.as_secs_f64() * 1e3, round);
        book(&mut phases, "  timing.assembly", t.assembly.as_secs_f64() * 1e3, round);
        book(&mut phases, "  timing.linear_solve", t.linear_solve.as_secs_f64() * 1e3, round);
        book(&mut phases, "  timing.cost_eval", t.cost_eval.as_secs_f64() * 1e3, round);
        book(&mut phases, "  timing.analysis", t.analysis.as_secs_f64() * 1e3, round);
        if let Some(s) = &t.setup {
            for (name, d) in s.parts() {
                book(&mut phases, &format!("    setup.{name}"), d.as_secs_f64() * 1e3, round);
            }
        }
        book(&mut phases, "solver drop", dropped, round);
    }
    println!("medians over rounds 1..{} [ms]:", o.rounds);
    for (name, v) in phases {
        println!("  {:<40} {:9.3}", name, median(v));
    }
}

/// The case solved once, its attempts counted.
fn replay(case: &str, settings: &Value, o: &Overrides) {
    let file = std::fs::File::open(case).unwrap_or_else(|e| panic!("{case}: {e}"));
    let t0 = std::time::Instant::now();
    let mut model: BaProblem =
        serde_json::from_reader(std::io::BufReader::new(file)).unwrap_or_else(|e| panic!("{case}: {e}"));
    let loaded = t0.elapsed().as_secs_f64();
    let attempts = Attempts::default();
    let cfg = lm_config(&settings["lm"], o).with_observer(attempts.observer());
    let opts = sparse_options(&settings["sparse"], o);
    let mut solver = SparseFaer::<f64>::from_options(&opts);
    let t1 = std::time::Instant::now();
    let r = model.solve_with(&mut solver, &cfg);
    let seconds = t1.elapsed().as_secs_f64();
    if let Some(plan) = solver.plan() {
        println!("grouping: {}", plan.grouping_summary());
    }
    let [accepted, failed, rejected] = attempts.get();
    println!("loaded in {loaded:.2} s");
    match r {
        Ok(r) => {
            println!("{:?}: {} attempts ({accepted} accepted, {failed} not factorized, {rejected} rejected), cost {:.10e} -> {:.10e} (Ceres convention), {seconds:.3} s",
                r.status, r.iterations, 0.5 * r.start_cost, 0.5 * r.end_cost);
            if let Some(g) = &r.gpu {
                println!("gpu: {:?} {} ({:?}), {:?}", g.backend, g.name, g.wide, g.work);
            }
        }
        Err(f) => println!("failed: {f} ({accepted} accepted, {failed} not factorized, {rejected} rejected), {seconds:.3} s"),
    }
}

fn main() {
    let (case, o) = parse_args();
    let settings_path = format!("{}.solve.json", case.strip_suffix(".json").unwrap_or(&case));
    let settings: Value = serde_json::from_reader(std::fs::File::open(&settings_path)
        .unwrap_or_else(|e| panic!("{settings_path}: {e}"))).unwrap_or_else(|e| panic!("{settings_path}: {e}"));
    let rec = &settings["record"];
    println!("case {case}: saved from a solve of {} attempts ({} accepted, {} not factorized, {} rejected), {}, final cost {}",
        rec["iterations"], rec["accepted"], rec["factorization_failures"], rec["rejected"], rec["termination"],
        rec["final_cost"]);
    if o.gpu.is_some() || o.mixed.is_some() {
        println!("replay with{}{}", o.gpu.as_deref().map(|g| format!(" gpu {g}")).unwrap_or_default(),
            o.mixed.map(|m| format!(" mixed {}", if m { "on" } else { "off" })).unwrap_or_default());
    }
    if o.rounds > 1 {
        rounds(&case, &settings, &o);
    } else {
        replay(&case, &settings, &o);
    }
}
