//! Writing the kernels: the law run on symbols, differentiated, and set down as Rust.

use crate::mixing::stored;
use crate::real::Real;
use crate::sym::{along, emit, gradient, without_shares, Count, Sym};
use std::fmt::Write as _;

/// The inputs of a kernel, declared once: each declaration hands back symbols for the law and remembers how the
/// input is spelt in the kernel's source and in its signature.
#[derive(Default)]
struct Inputs {
    spelt: Vec<String>,
    declared: Vec<(&'static str, String)>,
}

impl Inputs {
    fn next(&mut self, spelt: String) -> Sym {
        self.spelt.push(spelt);
        Sym::var(self.spelt.len() as u32 - 1)
    }
    fn scalar(&mut self, name: &'static str) -> Sym {
        self.declared.push((name, format!("{name}: R")));
        self.next(name.to_string())
    }
    fn vector<const P: usize>(&mut self, name: &'static str) -> [Sym; P] {
        self.declared.push((name, format!("{name}: &[R; {P}]")));
        std::array::from_fn(|i| self.next(format!("{name}[{i}]")))
    }
    fn matrix<const P: usize>(&mut self, name: &'static str) -> [[Sym; P]; P] {
        self.declared.push((name, format!("{name}: &[[R; {P}]; {P}]")));
        std::array::from_fn(|i| std::array::from_fn(|j| self.next(format!("{name}[{i}][{j}]"))))
    }
    /// The parameter list of a kernel that takes the inputs named, in that order.
    fn signature(&self, names: &[&str]) -> String {
        let one = |n: &&str| self.declared.iter().find(|d| d.0 == *n).expect("declared").1.clone();
        names.iter().map(one).collect::<Vec<_>>().join(", ")
    }
}

/// The kernels of the mixing law for P substances present, and how much arithmetic each does.
fn mixing<const P: usize>(out: &mut String) -> (Count, Count) {
    Sym::reset();
    let mut x = Inputs::default();
    let (q, kt, c, b, v) = (
        x.vector::<P>("q"),
        x.scalar("kt"),
        x.vector::<P>("c"),
        x.matrix::<P>("b"),
        x.vector::<P>("v"),
    );
    let spelt = |i: u32| x.spelt[i as usize].clone();
    let list = |from: usize| {
        (from..from + P)
            .map(|k| format!("{{{k}}}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let counted = |n: Count| format!("{} add, {} mul, {} div, {} ln", n.add, n.mul, n.div, n.ln);

    // the law on symbols; its gradient by one backward walk; the gradient's derivative along v by one forward walk
    let f = stored(&q, kt, &c, &b);
    let mu = gradient(f, &q);
    let hv = along(&mu, &q, &v);

    let outputs: Vec<Sym> = std::iter::once(f).chain(mu.iter().copied()).collect();
    let (body, n1) = emit(&outputs, &spelt, &format!("({{0}}, [{}])", list(1)));
    let _ = writeln!(
        out,
        "/// The stored energy and its potentials, {P} substance(s) present: {}.",
        counted(n1)
    );
    let _ = writeln!(
        out,
        "#[inline(always)]\npub fn mixing_{P}<R: Real>({}) -> (R, [R; {P}]) {{\n{body}}}\n",
        x.signature(&["q", "kt", "c", "b"])
    );

    let (body, n2) = emit(&hv, &spelt, &format!("[{}]", list(0)));
    let _ = writeln!(
        out,
        "/// The curvature of the stored energy applied to the direction v, {P} substance(s) present: {}.",
        counted(n2)
    );
    let _ = writeln!(
        out,
        "#[inline(always)]\npub fn mixing_curvature_{P}<R: Real>({}) -> [R; {P}] {{\n{body}}}\n",
        x.signature(&["q", "v", "kt", "c", "b"])
    );
    // the potentials with each share's logarithm struck out: finite where a substance is absent
    let rest = without_shares(&mu);
    let (body, n3) = emit(&rest, &spelt, &format!("[{}]", list(0)));
    let _ = writeln!(
        out,
        "/// The potentials less kT c ln(share): what is left where a substance is absent. {P} substance(s): {}.",
        counted(n3)
    );
    let _ = writeln!(
        out,
        "#[inline(always)]\npub fn mixing_rest_{P}<R: Real>({}) -> [R; {P}] {{\n{body}}}\n",
        x.signature(&["q", "kt", "c", "b"])
    );
    (n1, n2)
}

/// The kernels of the whole mixing law for NL liquids and NP particle populations present.
fn paste<const NL: usize, const NP: usize>(out: &mut String) {
    Sym::reset();
    let mut x = Inputs::default();
    let (ql, qp, kt, cl, b) = (
        x.vector::<NL>("ql"),
        x.vector::<NP>("qp"),
        x.scalar("kt"),
        x.vector::<NL>("cl"),
        x.matrix::<NL>("b"),
    );
    let (cp, phim, xe, a, pie) = (
        x.vector::<NP>("cp"),
        x.vector::<NP>("phim"),
        x.vector::<NP>("xe"),
        x.vector::<NP>("a"),
        x.vector::<NP>("pie"),
    );
    let (vl, vp) = (x.vector::<NL>("vl"), x.vector::<NP>("vp"));
    let spelt = |i: u32| x.spelt[i as usize].clone();
    let list = |from: usize, n: usize| {
        (from..from + n)
            .map(|k| format!("{{{k}}}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let counted = |n: Count| format!("{} add, {} mul, {} div, {} ln", n.add, n.mul, n.div, n.ln);
    let amounts: Vec<Sym> = ql.iter().chain(qp.iter()).copied().collect();
    let direction: Vec<Sym> = vl.iter().chain(vp.iter()).copied().collect();
    let given = ["kt", "cl", "b", "cp", "phim", "xe", "a", "pie"];

    let f = crate::paste::stored(&ql, &qp, kt, &cl, &b, &cp, &phim, &xe, &a, &pie);
    let mu = gradient(f, &amounts);
    let hv = along(&mu, &amounts, &direction);

    let outputs: Vec<Sym> = std::iter::once(f).chain(mu.iter().copied()).collect();
    let (body, n1) = emit(
        &outputs,
        &spelt,
        &format!("({{0}}, [{}], [{}])", list(1, NL), list(1 + NL, NP)),
    );
    let args = x.signature(&[&["ql", "qp"][..], &given[..]].concat());
    let _ = writeln!(
        out,
        "/// The whole mixing energy and its potentials, {NL} liquid(s) and {NP} particle population(s): {}.",
        counted(n1)
    );
    let _ = writeln!(
        out,
        "#[inline(always)]\npub fn paste_{NL}_{NP}<R: Real>({args}) -> (R, [R; {NL}], [R; {NP}]) {{\n{body}}}\n"
    );

    let (body, n2) = emit(&hv, &spelt, &format!("([{}], [{}])", list(0, NL), list(NL, NP)));
    let args = x.signature(&[&["ql", "qp", "vl", "vp"][..], &given[..]].concat());
    let _ = writeln!(out, "/// The curvature of the whole mixing energy applied to a direction, {NL} liquid(s) and {NP} population(s): {}.", counted(n2));
    let _ = writeln!(
        out,
        "#[inline(always)]\npub fn paste_curvature_{NL}_{NP}<R: Real>({args}) -> ([R; {NL}], [R; {NP}]) {{\n{body}}}\n"
    );
}

/// The kernel of the particles' law for NP populations: its energy, and for each population the rest of the
/// potential of exchanging particle for solution at a fixed thickness.
fn particles<const NP: usize>(out: &mut String) {
    Sym::reset();
    let mut x = Inputs::default();
    let (qp, liquid, kt) = (x.vector::<NP>("qp"), x.scalar("liquid"), x.scalar("kt"));
    let (cp, phim, xe, a, pie) = (
        x.vector::<NP>("cp"),
        x.vector::<NP>("phim"),
        x.vector::<NP>("xe"),
        x.vector::<NP>("a"),
        x.vector::<NP>("pie"),
    );
    let f = crate::paste::particles(&qp, liquid, kt, &cp, &phim, &xe, &a, &pie);
    let wrt: Vec<Sym> = qp.iter().copied().chain(std::iter::once(liquid)).collect();
    let d = gradient(f, &wrt);
    // particle in, the same volume of solution out
    let exchange: Vec<Sym> = (0..NP).map(|p| d[p] - d[NP]).collect();
    let outputs: Vec<Sym> = std::iter::once(f).chain(without_shares(&exchange)).collect();
    let list = (1..=NP).map(|k| format!("{{{k}}}")).collect::<Vec<_>>().join(", ");
    let (body, n) = emit(
        &outputs,
        &|i| x.spelt[i as usize].clone(),
        &format!("({{0}}, [{list}])"),
    );
    let _ = writeln!(
        out,
        "/// The particles' part of the mixing energy, {NP} population(s), and for each the potential of exchanging\n\
         /// particle for solution, less kT c ln(share): {} add, {} mul, {} div, {} ln.",
        n.add, n.mul, n.div, n.ln
    );
    let _ = writeln!(
        out,
        "#[inline(always)]\npub fn particles_{NP}<R: Real>({}) -> (R, [R; {NP}]) {{\n{body}}}\n",
        x.signature(&["qp", "liquid", "kt", "cp", "phim", "xe", "a", "pie"])
    );
}

/// The kernel of the crowding law: its energy, its slope and its curvature in the fraction x.
fn crowding(out: &mut String) {
    Sym::reset();
    let mut x = Inputs::default();
    let (at, phim, xe) = (x.scalar("x"), x.scalar("phim"), x.scalar("xe"));
    let f = crate::crowding::stored(at, phim, xe);
    let d = gradient(f, &[at]);
    let dd = along(&d, &[at], &[Sym::c(1.0)]);
    let (body, n) = emit(&[f, d[0], dd[0]], &|i| x.spelt[i as usize].clone(), "({0}, {1}, {2})");
    let _ = writeln!(
        out,
        "/// The crowding energy at fraction x, its slope and its curvature: {} add, {} mul, {} div, {} ln.",
        n.add, n.mul, n.div, n.ln
    );
    let _ = writeln!(
        out,
        "#[inline(always)]\npub fn crowding<R: Real>({}) -> (R, R, R) {{\n{body}}}\n",
        x.signature(&["x", "phim", "xe"])
    );
}

/// The whole text of `src/kernels.rs`.
pub fn kernels() -> String {
    let mut out = String::from(
        "//! WRITTEN BY `cargo run -p goo-law --bin goo-law-write`. Do not edit: change the law and write again.\n\
         //! A test fails if this file is not what the law now writes. Its exact arithmetic is part of goo's results.\n\
         #![allow(clippy::all, unused_variables, clippy::too_many_arguments)]\n#![cfg_attr(rustfmt, rustfmt::skip)]\n\nuse crate::real::Real;\n\n",
    );
    mixing::<1>(&mut out);
    mixing::<2>(&mut out);
    mixing::<3>(&mut out);
    mixing::<4>(&mut out);
    mixing::<6>(&mut out);
    mixing::<8>(&mut out);
    crowding(&mut out);
    paste::<1, 1>(&mut out);
    paste::<2, 1>(&mut out);
    paste::<2, 2>(&mut out);
    paste::<3, 1>(&mut out);
    particles::<1>(&mut out);
    particles::<2>(&mut out);
    out
}
