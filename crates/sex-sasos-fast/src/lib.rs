#![no_std]
#![forbid(unsafe_code)]

//! SexOS SASOS + PKU fast-path primitives.
//!
//! Models and verifies the three structural single-address-space speed
//! multipliers:
//!
//! 1. [`pku_direct_ipc`]: Zero-CR3, zero-TLB-flush, zero-runqueue direct IPC
//!    via x86_64 16-key MPK/PKRU transitions and one-shot reply tokens.
//! 2. [`huge_page_flip`]: Zero-copy 2 MiB huge-page ownership flips across
//!    protection domains with strict zero-aliasing and 512x dTLB savings.
//! 3. [`boot_dag`]: Topological parallel boot DAG planner separating
//!    `CriticalPathToPixels` from `DeferredPostDesktop` services.

pub mod boot_dag;
pub mod huge_page_flip;
pub mod pku_direct_ipc;

pub use boot_dag::{
    BootDagError, BootPhase, BootSchedule, BootService, ParallelBootDagPlanner, ScheduledService,
    DEFERRED_POST_DESKTOP_DELAY_MS,
};
pub use huge_page_flip::{
    FlipReceipt, HugePageError, HugePagePkuFlipper, SlabInfo, DTLB_SAVINGS_FACTOR,
    HUGE_PAGE_2M_BYTES, PAGE_4K_BYTES,
};
pub use pku_direct_ipc::{
    compute_domain_pkru, pkru_allows_read, pkru_allows_write, DirectCallOutcome, DirectCap,
    DirectIpcError, PkuDirectSwitch, ReplyToken, SwitchResult, KERNEL_SHARED_RO_KEY, MAX_PKU_KEYS,
    PKRU_ALL_DENIED, PKRU_NO_ACCESS, PKRU_READ_ONLY, PKRU_READ_WRITE,
};
