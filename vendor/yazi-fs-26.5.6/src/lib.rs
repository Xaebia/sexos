// SexOS: std::os::unix on Unix, std::os::hermit (the same OsStr/fd extensions) on Hermit.
#[cfg(unix)]
#[allow(unused_imports)]
pub(crate) use std::os::unix as sexos_os_unix;
#[cfg(target_os = "hermit")]
#[allow(unused_imports)]
pub(crate) use std::os::hermit as sexos_os_unix;

yazi_macro::mod_pub!(cha error mounts path provider);

yazi_macro::mod_flat!(cwd file files filter fns hash op scheme sorter sorting splatter stage url xdg);

pub fn init() {
	CWD.init(<_>::default());

	mounts::init();

	Xdg::load();
}
