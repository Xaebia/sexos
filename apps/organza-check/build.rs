// Asks the loader for a 1 MiB stack (the CPU reference is iterative, frames live in GPU memory).
fn main() { println!("cargo:rustc-link-arg-bins=-zstack-size=1048576"); }
