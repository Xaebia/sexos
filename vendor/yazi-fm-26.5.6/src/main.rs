#[cfg(all(not(target_os = "macos"), not(target_os = "windows"), not(target_os = "hermit")))] // SexOS: no jemalloc
#[global_allocator]
static GLOBAL: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

#[cfg(target_os = "hermit")]
use {sex_libc as _, sex_std as _}; // SexOS: program entry and the C library (Lua)

// SexOS: programs abort on panic, but mlua's `extern "C-unwind"` calls into Lua still name
// the unwinding personality. Nothing ever unwinds, so it is never called.
#[cfg(target_os = "hermit")]
#[unsafe(no_mangle)]
extern "C" fn rust_eh_personality() { std::process::abort() }

yazi_macro::mod_pub!(app cmp confirm help input mgr notify pick spot tasks which);

yazi_macro::mod_flat!(dispatcher executor logs panic root router signals);

#[tokio::main]
async fn main() -> anyhow::Result<()> {
	Panic::install();
	yazi_shared::init();

	Logs::start()?;
	_ = fdlimit::raise_fd_limit();

	yazi_tty::init();

	yazi_term::init();

	yazi_fs::init();

	yazi_config::init()?;

	yazi_vfs::init();

	yazi_adapter::init()?;

	yazi_boot::init();

	yazi_dds::init();

	yazi_widgets::init();

	yazi_watcher::init();

	yazi_runner::init(yazi_plugin::slim_lua);

	yazi_plugin::init()?;

	yazi_dds::serve();

	yazi_shared::LOCAL_SET.run_until(app::App::serve()).await
}
