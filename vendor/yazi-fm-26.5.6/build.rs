use std::{env, error::Error};

fn main() -> Result<(), Box<dyn Error>> {
	// SexOS: an ordinary program's 8 MiB stack (apps/rg/build.rs), and the image build's
	// layout retries: relink at SEX_LAYOUT_SEED when the program holds a refused instruction.
	if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("hermit") {
		println!("cargo:rustc-link-arg-bins=-zstack-size=8388608");
		println!("cargo:rerun-if-env-changed=SEX_LAYOUT_SEED");
		if let Some(seed) = env::var("SEX_LAYOUT_SEED").ok().filter(|s| !s.is_empty() && s != "0") {
			println!("cargo:rustc-link-arg-bins=--shuffle-sections=.rodata*={seed}");
			println!("cargo:rustc-link-arg-bins=--shuffle-sections=.text*={seed}");
		}
	}
	let dir = env::var("OUT_DIR").unwrap();

	// cargo build
	//   C:\Users\Ika\Desktop\yazi\target\release\build\yazi-fm-cfc94820f71daa30\out
	// cargo install
	//   C:\Users\Ika\AppData\Local\Temp\cargo-installTFU8cj\release\build\
	// yazi-fm-45dffef2500eecd0\out

	if dir.contains(r"\release\build\yazi-fm-") {
		panic!(
			"Unwinding must be enabled for Windows. Please use `cargo build --profile release-windows --locked` instead to build Yazi."
		);
	}

	let manifest = env::var_os("CARGO_MANIFEST_DIR").unwrap().to_string_lossy().replace(r"\", "/");
	if env::var_os("YAZI_CRATE_BUILD").is_none()
		&& (manifest.contains("/git/checkouts/yazi-")
			|| manifest.contains("/registry/src/index.crates.io-"))
	{
		panic!(
			"Due to Cargo's limitations, the `yazi-fm` and `yazi-cli` crates on crates.io must be built with `cargo install --force yazi-build`"
		);
	}

	Ok(())
}
