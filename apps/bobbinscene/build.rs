// Asks the loader for a 4 MiB stack; matches bobbinrun stack size.
fn main() {
    println!("cargo:rustc-link-arg-bins=-zstack-size=4194304");
}
