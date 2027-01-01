// The time this crate was built, for `SystemTime` until programs have a civil clock
// (see src/sys.rs). SOURCE_DATE_EPOCH wins, for reproducible builds.
fn main() {
    println!("cargo:rerun-if-env-changed=SOURCE_DATE_EPOCH");
    let now = std::env::var("SOURCE_DATE_EPOCH").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or_else(|| {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
    });
    println!("cargo:rustc-env=SEX_STD_BUILT={now}");
    host_symbols();
}

/// What this library gives a shared object it loads (src/dl.rs): every `#[no_mangle]`
/// function here, by name. Written as `HOST_NAMES` and a table of their addresses.
fn host_symbols() {
    println!("cargo:rerun-if-changed=src");
    let mut names: Vec<String> = Vec::new();
    let mut files: Vec<_> = std::fs::read_dir("src").unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "rs")).collect();
    files.sort();
    for file in files {
        let text = std::fs::read_to_string(&file).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            if line.trim() != "#[no_mangle]" { continue; }
            let Some(decl) = lines[i + 1..].iter().take(3).find(|l| l.contains("extern \"C\" fn ")) else { panic!("{}:{}: #[no_mangle] without a function", file.display(), i + 1) };
            let name = decl.split("extern \"C\" fn ").nth(1).unwrap().split(|c: char| !(c.is_alphanumeric() || c == '_')).next().unwrap();
            // The program's entry is no call a library makes.
            if name != "_start" && !names.iter().any(|n| n == name) { names.push(name.to_string()); }
        }
    }
    // Sorted lexicographically so `dl.rs` can resolve host symbols with O(log N) binary_search.
    names.sort();
    // The addresses come from an assembly table, not from `extern` declarations: a
    // second declaration of a function this crate defines, with another signature, is
    // an error for the Cranelift backend (the compiler on SexOS), and assembly names a
    // symbol without giving it one.
    let mut out = String::from("core::arch::global_asm!(\n    \".pushsection .data.rel.ro.sex_std_host,\\\"aw\\\",@progbits\",\n    \".balign 8\",\n    \".hidden __sex_std_host\",\n    \".globl __sex_std_host\",\n    \"__sex_std_host:\",\n");
    for name in &names { out += &format!("    \".quad {name}\",\n"); }
    out += "    \".popsection\",\n);\n";
    out += &format!("extern \"C\" {{\n    /// Addresses of what this library exports to shared objects, in `HOST_NAMES` order.\n    static __sex_std_host: [usize; {}];\n}}\n", names.len());
    out += &format!("/// Names of what this library exports to shared objects.\nstatic HOST_NAMES: [&[u8]; {}] = [\n", names.len());
    for name in &names { out += &format!("    b\"{name}\",\n"); }
    out += "];\n";
    std::fs::write(std::path::Path::new(&std::env::var("OUT_DIR").unwrap()).join("dl_host.rs"), out).unwrap();
}
