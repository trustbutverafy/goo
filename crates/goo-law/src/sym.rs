//! Symbols: a law given symbols writes down what it computes, and from that record its kernel is written.
//!
//! `Sym` is one more `Real`. Running a law on symbols builds the graph of its arithmetic, with every repeated
//! subexpression stored once. `gradient` walks that graph backwards once and returns every partial derivative
//! (the cost of a few evaluations, whatever the number of inputs); `along` differentiates forwards along a
//! direction; `emit` writes the result as straight-line Rust, generic over `Real` again, so the written kernel
//! itself runs in lanes and can be given dual numbers.
//!
//! The graph keeps the law's own shape: what the author shared stays shared, and sums are never regrouped. Two
//! kinds of rewrite are made, and they are kept apart.
//! - Exact ones, which cannot change a bit: x + 0, x * 1, x - (-y), x - x (for finite x), swapping the operands
//!   of a sum or product.
//! - Algebraic ones, equal as mathematics and possibly different in the last place. There are three: a product
//!   divided by one of its own factors loses that factor ((k c q) / q is k c); the derivative of ln(p / h) is
//!   taken as that of ln p - ln h; and a denominator used more than once is inverted once and multiplied.
//!
//! Tried and rejected, measured: keeping every product as one monomial removed 13 of 15 divisions and made the
//! kernel slower, because it destroyed the sharing between intermediate products.
//!
//! So a written kernel is the law to rounding, not bit for bit the law as typed. Its own bits are what goo's
//! results are made of, which is why the kernels are kept as source and tested against the exact derivatives.

use crate::real::Real;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::ops::{Add, Div, Mul, Sub};

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
enum Node {
    Var(u32),
    Const(u64),
    Add(u32, u32),
    Sub(u32, u32),
    Mul(u32, u32),
    Div(u32, u32),
    Ln(u32),
    Exp(u32),
    /// `Real::ln_share`: part, rest, inverse of the total.
    LnShare(u32, u32, u32),
    /// `Real::if_positive`: the test, then, otherwise.
    IfPositive(u32, u32, u32),
}

#[derive(Default)]
struct Graph {
    nodes: Vec<Node>,
    seen: HashMap<Node, u32>,
}

thread_local! {
    static GRAPH: RefCell<Graph> = RefCell::new(Graph::default());
}

/// A node of the graph being recorded on this thread.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Sym(u32);

fn intern(n: Node) -> Sym {
    GRAPH.with(|g| {
        let mut g = g.borrow_mut();
        if let Some(&i) = g.seen.get(&n) {
            return Sym(i);
        }
        let i = g.nodes.len() as u32;
        g.nodes.push(n);
        g.seen.insert(n, i);
        Sym(i)
    })
}

fn node(s: Sym) -> Node {
    GRAPH.with(|g| g.borrow().nodes[s.0 as usize])
}

fn constant(s: Sym) -> Option<f64> {
    match node(s) {
        Node::Const(b) => Some(f64::from_bits(b)),
        _ => None,
    }
}

/// `a` with the factor `f` taken out, if `a` is `f` or a product that has `f` among its factors.
fn without_factor(a: Sym, f: Sym) -> Option<Sym> {
    if a == f {
        return Some(Sym::c(1.0));
    }
    let Node::Mul(x, y) = node(a) else { return None };
    if let Some(rest) = without_factor(Sym(x), f) {
        return Some(rest * Sym(y));
    }
    without_factor(Sym(y), f).map(|rest| Sym(x) * rest)
}

impl Sym {
    /// Forget everything recorded on this thread.
    pub fn reset() {
        GRAPH.with(|g| *g.borrow_mut() = Graph::default());
    }
    /// The i-th input.
    pub fn var(i: u32) -> Sym {
        intern(Node::Var(i))
    }
    fn is(self, x: f64) -> bool {
        constant(self).is_some_and(|c| c.to_bits() == x.to_bits())
    }
    fn neg(self) -> Sym {
        Sym::c(-1.0) * self // exact: multiplying by -1 only flips the sign
    }
    /// y, if this is (-1) * y.
    fn negated(self) -> Option<Sym> {
        match node(self) {
            Node::Mul(x, y) if Sym(x).is(-1.0) => Some(Sym(y)),
            Node::Mul(x, y) if Sym(y).is(-1.0) => Some(Sym(x)),
            _ => None,
        }
    }
}

impl Add for Sym {
    type Output = Sym;
    fn add(self, o: Sym) -> Sym {
        match (constant(self), constant(o)) {
            (Some(a), Some(b)) => Sym::c(a + b),
            _ if self.is(0.0) => o,
            _ if o.is(0.0) => self,
            _ if o.negated().is_some() => self - o.negated().unwrap(),
            _ if self.negated().is_some() => o - self.negated().unwrap(),
            _ => intern(Node::Add(self.0.min(o.0), self.0.max(o.0))),
        }
    }
}
impl Sub for Sym {
    type Output = Sym;
    fn sub(self, o: Sym) -> Sym {
        match (constant(self), constant(o)) {
            (Some(a), Some(b)) => Sym::c(a - b),
            _ if o.is(0.0) => self,
            _ if self == o => Sym::c(0.0), // exact for every finite value
            _ if self.is(0.0) => o.neg(),
            _ if o.negated().is_some() => self + o.negated().unwrap(),
            _ => intern(Node::Sub(self.0, o.0)),
        }
    }
}
impl Mul for Sym {
    type Output = Sym;
    fn mul(self, o: Sym) -> Sym {
        match (constant(self), constant(o)) {
            (Some(a), Some(b)) => Sym::c(a * b),
            _ if self.is(0.0) || o.is(0.0) => Sym::c(0.0),
            _ if self.is(1.0) => o,
            _ if o.is(1.0) => self,
            _ if matches!(node(self), Node::Div(_, d) if d == o.0) => Sym(match node(self) {
                Node::Div(n, _) => n, // (n / d) * d
                _ => unreachable!(),
            }),
            _ if matches!(node(o), Node::Div(_, d) if d == self.0) => o * self,
            _ => intern(Node::Mul(self.0.min(o.0), self.0.max(o.0))),
        }
    }
}
impl Div for Sym {
    type Output = Sym;
    fn div(self, o: Sym) -> Sym {
        match (constant(self), constant(o)) {
            (Some(a), Some(b)) => Sym::c(a / b),
            _ if self.is(0.0) => Sym::c(0.0),
            _ if o.is(1.0) => self,
            _ => without_factor(self, o).unwrap_or_else(|| intern(Node::Div(self.0, o.0))),
        }
    }
}
impl Real for Sym {
    fn c(x: f64) -> Sym {
        intern(Node::Const(x.to_bits()))
    }
    fn ln(self) -> Sym {
        match constant(self) {
            Some(a) => Sym::c(crate::real::ln(a)),
            None => intern(Node::Ln(self.0)),
        }
    }
    fn exp(self) -> Sym {
        match constant(self) {
            Some(a) => Sym::c(crate::real::exp(a)),
            None => intern(Node::Exp(self.0)),
        }
    }
    fn ln_share(self, rest: Sym, inv_total: Sym) -> Sym {
        intern(Node::LnShare(self.0, rest.0, inv_total.0))
    }
    fn if_positive(self, then: Sym, otherwise: Sym) -> Sym {
        if then == otherwise {
            return then;
        }
        intern(Node::IfPositive(self.0, then.0, otherwise.0))
    }
}

/// Every partial derivative of `root` with respect to `wrt`, by one backward walk of the graph.
pub fn gradient(root: Sym, wrt: &[Sym]) -> Vec<Sym> {
    let n = root.0 as usize + 1;
    let mut adj: Vec<Option<Sym>> = vec![None; n];
    adj[root.0 as usize] = Some(Sym::c(1.0));
    fn give(adj: &mut [Option<Sym>], to: u32, what: Sym, negative: bool) {
        let slot = &mut adj[to as usize];
        *slot = Some(match (*slot, negative) {
            (None, false) => what,
            (None, true) => what.neg(),
            (Some(had), false) => had + what,
            (Some(had), true) => had - what,
        });
    }
    for id in (0..n as u32).rev() {
        let Some(a) = adj[id as usize] else { continue };
        match node(Sym(id)) {
            Node::Add(x, y) => {
                give(&mut adj, x, a, false);
                give(&mut adj, y, a, false);
            }
            Node::Sub(x, y) => {
                give(&mut adj, x, a, false);
                give(&mut adj, y, a, true);
            }
            Node::Mul(x, y) => {
                give(&mut adj, x, a * Sym(y), false);
                give(&mut adj, y, a * Sym(x), false);
            }
            Node::Div(x, y) => {
                give(&mut adj, x, a / Sym(y), false);
                give(&mut adj, y, a * Sym(id) / Sym(y), true); // d(x/y)/dy = -(x/y)/y, reusing the quotient
            }
            Node::Ln(x) => match node(Sym(x)) {
                Node::Div(p, h) => {
                    give(&mut adj, p, a / Sym(p), false); // ln(p / h) as ln p - ln h
                    give(&mut adj, h, a / Sym(h), true);
                }
                _ => give(&mut adj, x, a / Sym(x), false),
            },
            Node::Exp(x) => give(&mut adj, x, a * Sym(id), false), // d exp(x) = exp(x) dx, reusing the value
            Node::LnShare(part, _, inv) => {
                give(&mut adj, part, a / Sym(part), false); // as ln(part) + ln(inv_total)
                give(&mut adj, inv, a / Sym(inv), false);
            }
            Node::IfPositive(test, then, otherwise) => {
                let zero = Sym::c(0.0);
                give(&mut adj, then, Sym(test).if_positive(a, zero), false);
                give(&mut adj, otherwise, Sym(test).if_positive(zero, a), false);
            }
            Node::Var(_) | Node::Const(_) => {}
        }
    }
    wrt.iter()
        .map(|v| adj.get(v.0 as usize).copied().flatten().unwrap_or(Sym::c(0.0)))
        .collect()
}

/// The derivative of each of `outputs` along the direction `dir` in the inputs `wrt`, by one forward walk.
pub fn along(outputs: &[Sym], wrt: &[Sym], dir: &[Sym]) -> Vec<Sym> {
    let n = outputs.iter().map(|s| s.0).max().map_or(0, |m| m as usize + 1);
    let zero = Sym::c(0.0);
    let mut tan = vec![zero; n.max(zero.0 as usize + 1)];
    for id in 0..n as u32 {
        let t = |i: u32| tan[i as usize];
        let d = match node(Sym(id)) {
            Node::Var(_) => wrt.iter().position(|w| w.0 == id).map_or(zero, |k| dir[k]),
            Node::Const(_) => zero,
            Node::Add(x, y) => t(x) + t(y),
            Node::Sub(x, y) => t(x) - t(y),
            Node::Mul(x, y) => t(x) * Sym(y) + Sym(x) * t(y),
            Node::Div(x, y) => (t(x) - Sym(id) * t(y)) / Sym(y),
            Node::Ln(x) => match node(Sym(x)) {
                Node::Div(p, h) => t(p) / Sym(p) - t(h) / Sym(h),
                _ => t(x) / Sym(x),
            },
            Node::Exp(x) => t(x) * Sym(id),
            Node::LnShare(part, _, inv) => t(part) / Sym(part) + t(inv) / Sym(inv),
            Node::IfPositive(test, then, otherwise) => Sym(test).if_positive(t(then), t(otherwise)),
        };
        tan[id as usize] = d;
    }
    outputs.iter().map(|o| tan[o.0 as usize]).collect()
}

/// Each of `outputs` with every logarithm of a share taken to be zero.
///
/// A potential is `kT c ln(share)` plus a rest. The logarithm is minus infinity where the substance is absent; the
/// rest is finite there. Where an energy is linear in its share-logarithms (an entropy `c q ln(share)` is), the
/// rest of its potential is the potential with those logarithms struck out: what differentiating the logarithm
/// itself contributed stays, the logarithm's own value goes.
pub fn without_shares(outputs: &[Sym]) -> Vec<Sym> {
    fn go(memo: &mut HashMap<u32, Sym>, id: u32) -> Sym {
        if let Some(&s) = memo.get(&id) {
            return s;
        }
        let out = match node(Sym(id)) {
            Node::Var(_) | Node::Const(_) => Sym(id),
            Node::LnShare(..) => Sym::c(0.0),
            Node::Add(x, y) => go(memo, x) + go(memo, y),
            Node::Sub(x, y) => go(memo, x) - go(memo, y),
            Node::Mul(x, y) => go(memo, x) * go(memo, y),
            Node::Div(x, y) => go(memo, x) / go(memo, y),
            Node::Ln(x) => go(memo, x).ln(),
            Node::Exp(x) => go(memo, x).exp(),
            Node::IfPositive(t, a, b) => go(memo, t).if_positive(go(memo, a), go(memo, b)),
        };
        memo.insert(id, out);
        out
    }
    let mut memo = HashMap::new();
    outputs.iter().map(|o| go(&mut memo, o.0)).collect()
}

/// How much arithmetic a written kernel does.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct Count {
    pub add: u32,
    pub mul: u32,
    pub div: u32,
    pub ln: u32,
}

/// The body of a kernel: one `let` per operation that `outputs` need, in the order they were recorded, then
/// `result` with each `{k}` replaced by the k-th output. `input` names the i-th input in the kernel's source.
pub fn emit(outputs: &[Sym], input: &dyn Fn(u32) -> String, result: &str) -> (String, Count) {
    let n = outputs.iter().map(|s| s.0).max().map_or(0, |m| m as usize + 1);
    let mut need = vec![false; n];
    let mut divides = vec![0u32; n]; // how many needed quotients each node is the denominator of
    let mut stack: Vec<u32> = outputs.iter().map(|s| s.0).collect();
    while let Some(id) = stack.pop() {
        if std::mem::replace(&mut need[id as usize], true) {
            continue;
        }
        match node(Sym(id)) {
            Node::Div(x, y) => {
                divides[y as usize] += 1;
                stack.extend([x, y]);
            }
            Node::Add(x, y) | Node::Sub(x, y) | Node::Mul(x, y) => stack.extend([x, y]),
            Node::Ln(x) | Node::Exp(x) => stack.push(x),
            Node::LnShare(x, y, z) | Node::IfPositive(x, y, z) => stack.extend([x, y, z]),
            Node::Var(_) | Node::Const(_) => {}
        }
    }
    let name = |id: u32| match node(Sym(id)) {
        Node::Var(i) => input(i),
        Node::Const(b) => format!("R::c({:?})", f64::from_bits(b)),
        _ => format!("t{id}"),
    };
    let (mut body, mut count) = (String::new(), Count::default());
    let mut inverted = vec![false; n];
    for id in 0..n as u32 {
        if !need[id as usize] {
            continue;
        }
        let line = match node(Sym(id)) {
            Node::Var(_) | Node::Const(_) => continue,
            Node::Add(x, y) => (count.add += 1, format!("{} + {}", name(x), name(y))).1,
            Node::Sub(x, y) => (count.add += 1, format!("{} - {}", name(x), name(y))).1,
            Node::Mul(x, y) => (count.mul += 1, format!("{} * {}", name(x), name(y))).1,
            Node::Div(x, y) if divides[y as usize] > 1 => {
                if !std::mem::replace(&mut inverted[y as usize], true) {
                    count.div += 1;
                    let _ = writeln!(body, "    let r{y} = R::c(1.0) / {};", name(y));
                }
                (count.mul += 1, format!("{} * r{y}", name(x))).1
            }
            Node::Div(x, y) => (count.div += 1, format!("{} / {}", name(x), name(y))).1,
            Node::Ln(x) => (count.ln += 1, format!("{}.ln()", name(x))).1,
            Node::Exp(x) => (count.ln += 1, format!("{}.exp()", name(x))).1,
            Node::LnShare(x, y, z) => (count.ln += 1, format!("{}.ln_share({}, {})", name(x), name(y), name(z))).1,
            Node::IfPositive(x, y, z) => format!("{}.if_positive({}, {})", name(x), name(y), name(z)),
        };
        let _ = writeln!(body, "    let t{id} = {line};");
    }
    let mut last = result.to_string();
    for (k, o) in outputs.iter().enumerate() {
        last = last.replace(&format!("{{{k}}}"), &name(o.0));
    }
    let _ = writeln!(body, "    {last}");
    (body, count)
}
