//! Writes `src/kernels.rs` from the law.
fn main() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/src/kernels.rs");
    let text = goo_law::write::kernels();
    std::fs::write(path, &text).expect("src/kernels.rs");
    println!("wrote {path}: {} lines", text.lines().count());
}
