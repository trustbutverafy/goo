//! goo's build service.
//!
//!     cargo xtask ci [--no-bench]   format, lint, test, build the window, then the benchmarks against their budgets;
//!                                   one run at a time
//!     cargo xtask serve             run `ci` whenever the tree changes, until stopped
//!     cargo xtask status            the last run
//!     cargo xtask spike NAME        build spikes/NAME.rs for the baseline and for this CPU, run both, keep the output
//!
//! Why a service and not bare cargo: several painters and agents work on one machine, and a benchmark taken
//! while something else builds is not a measurement (docs/RUST-BRIEF.md: every contaminated timing of
//! 2026-11-16). So a run holds a lock for its whole length, records the machine's load beside its timings, and
//! is written to out/build/ where people, agents and the app can read it: runs/<stamp>-<commit>/ holds the logs
//! and result.json, latest.json and latest.txt are the last run, bench.tsv is every benchmark ever taken.

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::time::{Duration, Instant};

/// Above this one-minute load average the machine is doing something else, and a benchmark over its budget is
/// reported as noisy, not as a failure. A guess, to be replaced when it is wrong.
const QUIET_LOAD: f64 = 2.5;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask sits in the workspace")
        .to_path_buf();
    match args.first().map(String::as_str) {
        Some("ci") => ci(&root, !args.iter().any(|a| a == "--no-bench")),
        Some("serve") => serve(&root),
        Some("spike") => match args.get(1) {
            Some(name) => spike(&root, name),
            None => {
                eprintln!("usage: cargo xtask spike NAME   (runs spikes/NAME.rs)");
                ExitCode::from(2)
            }
        },
        Some("status") => match fs::read_to_string(root.join("out/build/latest.txt")) {
            Ok(s) => {
                print!("{s}");
                ExitCode::SUCCESS
            }
            Err(_) => {
                eprintln!("no run yet: cargo xtask ci");
                ExitCode::from(2)
            }
        },
        _ => {
            eprintln!("usage: cargo xtask ci [--no-bench] | serve | status | spike NAME");
            ExitCode::from(2)
        }
    }
}

// ---------------------------------------------------------------------------------------------- one run

struct Stage {
    name: &'static str,
    ok: bool,
    seconds: f64,
    log: String,
}

struct Bench {
    name: String,
    cells: u64,
    threads: u64,
    ns: f64,
    digest: String,
    budget: Option<f64>,
}

fn ci(root: &Path, with_bench: bool) -> ExitCode {
    let build = root.join("out/build");
    fs::create_dir_all(build.join("runs")).expect("out/build");
    // one run at a time, across every terminal and agent on this machine; the lock goes when the process does
    let lock = File::create(build.join("lock")).expect("out/build/lock");
    if lock.try_lock().is_err() {
        println!("another build is running; waiting for it");
        lock.lock().expect("lock");
    }

    let stamp = out_of(root, "date", &["-u", "+%Y%m%dT%H%M%SZ"]);
    let commit = out_of(root, "git", &["rev-parse", "--short", "HEAD"]);
    let dirty = !out_of(root, "git", &["status", "--porcelain"]).is_empty();
    let id = format!("{stamp}-{commit}{}", if dirty { "-dirty" } else { "" });
    let dir = build.join("runs").join(&id);
    fs::create_dir_all(&dir).expect("run directory");

    let mut plan: Vec<(&'static str, Vec<&str>)> = vec![
        ("fmt", vec!["fmt", "--all", "--check"]),
        (
            "clippy",
            vec!["clippy", "--workspace", "--all-targets", "--", "-D", "warnings"],
        ),
        ("test", vec!["test", "--workspace"]),
        // the same tests built for this CPU: there the faces and the kernels are worked four cells at a time by
        // AVX2's own instructions, and must give the bits the plain build gives
        ("native", vec!["test", "--workspace", "--target-dir", "target/native"]),
        // the window is a leaf outside the workspace: only that it still builds against the core
        (
            "view",
            vec!["build", "--release", "-q", "--manifest-path", "view/Cargo.toml"],
        ),
    ];
    if with_bench {
        plan.push((
            "bench",
            vec!["run", "--release", "-q", "-p", "goo-core", "--bin", "goo-bench"],
        ));
        // the law's kernels are measured as built for this CPU (see `native`), in a target directory of their own
        plan.push((
            "law",
            vec![
                "run",
                "--release",
                "-q",
                "-p",
                "goo-law",
                "--bin",
                "goo-law-bench",
                "--target-dir",
                "target/native",
            ],
        ));
        plan.push((
            "world",
            vec![
                "run",
                "--release",
                "-q",
                "-p",
                "goo-world",
                "--bin",
                "goo-world-bench",
                "--target-dir",
                "target/native",
            ],
        ));
        plan.push((
            "paste",
            vec![
                "run",
                "--release",
                "-q",
                "-p",
                "goo-substance",
                "--bin",
                "goo-substance-bench",
                "--target-dir",
                "target/native",
            ],
        ));
        plan.push((
            "light",
            vec![
                "run",
                "--release",
                "-q",
                "-p",
                "goo-light",
                "--bin",
                "goo-light-bench",
                "--target-dir",
                "target/native",
            ],
        ));
    }
    let native = |c: &mut Command, name: &str| {
        if matches!(name, "law" | "world" | "paste" | "light" | "native" | "view") {
            c.env("RUSTFLAGS", "-C target-cpu=native");
        }
    };

    let mut stages: Vec<Stage> = Vec::new();
    let mut benches: Vec<Bench> = Vec::new();
    let mut load = f64::NAN;
    let mut problems: Vec<String> = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    for (k, (name, args)) in plan.iter().enumerate() {
        if !problems.is_empty() {
            break; // a later stage's result would describe a tree that has already failed
        }
        if measured(name).is_some() {
            // build first, so that the load is read after the compiler has stopped
            let mut build = Command::new("cargo");
            build.arg("build").args(&args[1..]).current_dir(root);
            native(&mut build, name);
            let _ = build.status();
            load = load_average();
        }
        let log = format!("{:02}-{name}.log", k + 1);
        let t = Instant::now();
        let mut run = Command::new("cargo");
        run.args(args).current_dir(root).stdin(Stdio::null());
        native(&mut run, name);
        let out = run.output();
        let seconds = t.elapsed().as_secs_f64();
        let (ok, stdout, stderr) = match out {
            Ok(o) => (o.status.success(), o.stdout, o.stderr),
            Err(e) => (false, Vec::new(), format!("could not run cargo: {e}").into_bytes()),
        };
        let mut f = File::create(dir.join(&log)).expect("log");
        f.write_all(&stdout).and_then(|_| f.write_all(&stderr)).expect("log");
        if !ok {
            problems.push(format!("{name} failed: see {}", dir.join(&log).display()));
        }
        if let (Some(from), true) = (measured(name), ok) {
            let found = read_benches(&String::from_utf8_lossy(&stdout), &budgets(root, from));
            judge(&found, load, &mut problems, &mut notes);
            benches.extend(found);
        }
        stages.push(Stage { name, ok, seconds, log });
    }
    let ok = problems.is_empty();

    // ---- the record
    let mut text = format!("{} {id}", if ok { "PASS" } else { "FAIL" });
    if !load.is_nan() {
        let _ = write!(text, "  load {load:.2}");
    }
    text.push('\n');
    for s in &stages {
        let _ = writeln!(
            text,
            "  {:7} {:4} {:6.1} s",
            s.name,
            if s.ok { "ok" } else { "FAIL" },
            s.seconds
        );
    }
    for (name, _) in plan.iter().skip(stages.len()) {
        let _ = writeln!(text, "  {name:7} not run");
    }
    for b in &benches {
        let budget = b
            .budget
            .map(|x| format!("budget {x}"))
            .unwrap_or_else(|| "no budget".into());
        let _ = writeln!(
            text,
            "  {:8} {:8} cells {:3} threads {:8.3} ns/cell  {budget}",
            b.name, b.cells, b.threads, b.ns
        );
    }
    for p in &problems {
        let _ = writeln!(text, "  PROBLEM {p}");
    }
    for n in &notes {
        let _ = writeln!(text, "  note    {n}");
    }
    let _ = writeln!(text, "  logs    {}", dir.display());

    let mut json = format!(
        "{{\"id\":\"{id}\",\"stamp\":\"{stamp}\",\"commit\":\"{commit}\",\"dirty\":{dirty},\"ok\":{ok},\"load\":{},\"stages\":[",
        if load.is_nan() { "null".to_string() } else { format!("{load}") }
    );
    for (i, s) in stages.iter().enumerate() {
        let _ = write!(
            json,
            "{}{{\"name\":\"{}\",\"ok\":{},\"seconds\":{:.3},\"log\":\"{}\"}}",
            if i > 0 { "," } else { "" },
            s.name,
            s.ok,
            s.seconds,
            s.log
        );
    }
    json.push_str("],\"bench\":[");
    for (i, b) in benches.iter().enumerate() {
        let budget = b.budget.map(|x| x.to_string()).unwrap_or_else(|| "null".into());
        let _ = write!(
            json,
            "{}{{\"name\":\"{}\",\"cells\":{},\"threads\":{},\"ns_per_cell\":{},\"digest\":\"{}\",\"budget\":{budget}}}",
            if i > 0 { "," } else { "" }, b.name, b.cells, b.threads, b.ns, b.digest
        );
    }
    json.push_str("],\"problems\":[");
    for (i, p) in problems.iter().enumerate() {
        let _ = write!(
            json,
            "{}\"{}\"",
            if i > 0 { "," } else { "" },
            p.replace('\\', "\\\\").replace('"', "\\\"")
        );
    }
    json.push_str("]}\n");

    fs::write(dir.join("result.json"), &json).expect("result.json");
    fs::write(build.join("latest.json"), &json).expect("latest.json");
    fs::write(build.join("latest.txt"), &text).expect("latest.txt");
    if !benches.is_empty() {
        let path = build.join("bench.tsv");
        let new = !path.exists();
        let mut f = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .expect("bench.tsv");
        if new {
            writeln!(f, "stamp\tcommit\tdirty\tload\tname\tcells\tthreads\tns_per_cell").expect("bench.tsv");
        }
        for b in &benches {
            writeln!(
                f,
                "{stamp}\t{commit}\t{dirty}\t{load:.2}\t{}\t{}\t{}\t{}",
                b.name, b.cells, b.threads, b.ns
            )
            .expect("bench.tsv");
        }
    }
    print!("{text}");
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// The crate whose benchmarks a stage runs, if it is a stage that measures.
fn measured(stage: &str) -> Option<&'static str> {
    match stage {
        "bench" => Some("goo-core"),
        "law" => Some("goo-law"),
        "world" => Some("goo-world"),
        "paste" => Some("goo-substance"),
        "light" => Some("goo-light"),
        _ => None,
    }
}

/// Budgets: crates/NAME/budgets.tsv, lines of `name threads ns_per_cell`; threads is a number or `all`.
fn budgets(root: &Path, of: &str) -> Vec<(String, String, f64)> {
    let text = fs::read_to_string(root.join("crates").join(of).join("budgets.tsv")).unwrap_or_default();
    text.lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .filter_map(|l| {
            let mut p = l.split_whitespace();
            Some((p.next()?.to_string(), p.next()?.to_string(), p.next()?.parse().ok()?))
        })
        .collect()
}

fn read_benches(stdout: &str, budgets: &[(String, String, f64)]) -> Vec<Bench> {
    let all = std::thread::available_parallelism()
        .map(|n| n.get() as u64)
        .unwrap_or(1);
    stdout
        .lines()
        .filter_map(|l| {
            let p: Vec<&str> = l.split('\t').collect();
            if p.len() != 5 {
                return None;
            }
            let threads: u64 = p[2].parse().ok()?;
            let budget = budgets
                .iter()
                .find(|(n, t, _)| n == p[0] && (t.parse() == Ok(threads) || (t == "all" && threads == all)))
                .map(|b| b.2);
            Some(Bench {
                name: p[0].into(),
                cells: p[1].parse().ok()?,
                threads,
                ns: p[3].parse().ok()?,
                digest: p[4].into(),
                budget,
            })
        })
        .collect()
}

fn judge(benches: &[Bench], load: f64, problems: &mut Vec<String>, notes: &mut Vec<String>) {
    for b in benches {
        // the same work on another number of threads must give the same bits: checked here at full size
        if let Some(first) = benches.iter().find(|o| o.name == b.name) {
            if first.digest != b.digest {
                problems.push(format!(
                    "{} gives other bits on {} threads than on {}",
                    b.name, b.threads, first.threads
                ));
            }
        }
        if let Some(budget) = b.budget {
            if b.ns > budget {
                let what = format!(
                    "{} on {} threads: {:.3} ns/cell, over its budget of {budget}",
                    b.name, b.threads, b.ns
                );
                if load > QUIET_LOAD {
                    notes.push(format!("{what}; not counted, the machine was busy (load {load:.2})"));
                } else {
                    problems.push(what);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------- a spike

/// A spike is one file with no dependencies that answers a question with numbers. It is built twice, for the
/// x86-64 baseline and for this CPU, so that its digests can be compared across instruction sets, and it runs
/// under the same lock as a build so that nothing else is measuring beside it.
fn spike(root: &Path, name: &str) -> ExitCode {
    let source = root.join("spikes").join(format!("{name}.rs"));
    if !source.exists() {
        eprintln!("no such spike: {}", source.display());
        return ExitCode::from(2);
    }
    let out = root.join("out/build/spikes").join(name);
    let bin = root.join("target/spikes");
    fs::create_dir_all(&out)
        .and_then(|_| fs::create_dir_all(&bin))
        .expect("spike directories");
    let lock = File::create(root.join("out/build/lock")).expect("out/build/lock");
    if lock.try_lock().is_err() {
        println!("another build is running; waiting for it");
        lock.lock().expect("lock");
    }
    let stamp = out_of(root, "date", &["-u", "+%Y%m%dT%H%M%SZ"]);
    let commit = out_of(root, "git", &["rev-parse", "--short", "HEAD"]);
    let mut text = format!(
        "spike {name}  {stamp}  commit {commit}  {}\n",
        out_of(root, "rustc", &["--version"])
    );
    let mut ok = true;
    for (label, flags) in [
        ("baseline x86-64", &[][..]),
        ("this CPU", &["-C", "target-cpu=native"][..]),
    ] {
        let exe = bin.join(format!(
            "{name}-{}",
            if flags.is_empty() { "baseline" } else { "native" }
        ));
        let built = Command::new("rustc")
            .args(["--edition", "2021", "-C", "opt-level=3"])
            .args(flags)
            .arg(&source)
            .arg("-o")
            .arg(&exe)
            .current_dir(root)
            .output();
        match built {
            Ok(o) if o.status.success() => {
                let load = load_average();
                let run = Command::new(&exe).current_dir(root).output();
                let body = run
                    .map(|r| String::from_utf8_lossy(&r.stdout).into_owned())
                    .unwrap_or_else(|e| format!("could not run: {e}\n"));
                let _ = write!(text, "\n== built for {label}; load {load:.2}\n{body}");
            }
            Ok(o) => {
                ok = false;
                let _ = write!(
                    text,
                    "\n== built for {label}: DID NOT COMPILE\n{}",
                    String::from_utf8_lossy(&o.stderr)
                );
            }
            Err(e) => {
                ok = false;
                let _ = write!(text, "\n== built for {label}: could not run rustc: {e}\n");
            }
        }
    }
    let path = out.join(format!("{stamp}-{commit}.txt"));
    fs::write(&path, &text).expect("spike record");
    print!("{text}");
    println!("\nkept at {}", path.display());
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

// ---------------------------------------------------------------------------------------------- the service

fn serve(root: &Path) -> ExitCode {
    println!("watching {} (ctrl-c stops)", root.display());
    let mut built = String::new();
    loop {
        let now = fingerprint(root);
        if now != built {
            std::thread::sleep(Duration::from_secs(1)); // let an editor finish writing
            if fingerprint(root) == now {
                ci(root, true);
                built = now; // not the tree as it is now: what changed during the run is built next
            }
        }
        std::thread::sleep(Duration::from_secs(2));
    }
}

/// What the tree is: the commit, what differs from it, and when each differing file was last written.
fn fingerprint(root: &Path) -> String {
    let mut fp = out_of(root, "git", &["rev-parse", "HEAD"]);
    let status = out_of(root, "git", &["status", "--porcelain", "--untracked-files=all"]);
    for line in status.lines() {
        fp.push('\n');
        fp.push_str(line);
        let path: PathBuf = root.join(line.get(3..).unwrap_or("").trim_matches('"'));
        if let Ok(m) = fs::metadata(&path) {
            let _ = write!(fp, " {} {:?}", m.len(), m.modified().ok());
        }
    }
    fp
}

// ---------------------------------------------------------------------------------------------- the machine

fn out_of(root: &Path, program: &str, args: &[&str]) -> String {
    Command::new(program)
        .args(args)
        .current_dir(root)
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default()
}

/// The one-minute load average, or NaN where it cannot be read.
fn load_average() -> f64 {
    let text =
        fs::read_to_string("/proc/loadavg").unwrap_or_else(|_| out_of(Path::new("."), "sysctl", &["-n", "vm.loadavg"]));
    text.split_whitespace().find_map(|t| t.parse().ok()).unwrap_or(f64::NAN)
}
