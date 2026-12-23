// SexOS: std::os::unix on Unix, std::os::hermit (the same OsStr/fd extensions) on Hermit.
#[cfg(unix)]
#[allow(unused_imports)]
pub(crate) use std::os::unix as sexos_os_unix;
#[cfg(target_os = "hermit")]
#[allow(unused_imports)]
pub(crate) use std::os::hermit as sexos_os_unix;

yazi_macro::mod_pub!(data event loc path pool scheme shell strand translit url wtf8);

yazi_macro::mod_flat!(alias bytes chars completion_token condition debounce env id kebab_cased_string last_value layer localset natsort non_empty_string os predictor snake_cased_string source terminal tests throttle time utf8);

pub fn init() {
	LOCAL_SET.with(tokio::task::LocalSet::new);

	LOG_LEVEL.replace(<_>::from(std::env::var("YAZI_LOG").unwrap_or_default()));

	#[cfg(unix)] // SexOS: no user accounts on Hermit
	USERS_CACHE.with(<_>::default);

	pool::init();
	event::Event::init();
}
