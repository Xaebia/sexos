// SPDX-License-Identifier: GPL-3.0-only
//! Host regression guard for `sexgpu-nv` NVK v3 pinned VAS fast-path wiring.
//!
//! Ensures `servers/sexgpu-nv/src/nvk_v3_fixture.rs` routes every `PinTable`-backed
//! sparse/unmap call through `DynamicVas::{apply_sparse_pinned, unmap_range_pinned}`
//! rather than per-page closure probes (`is_mapped`/`is_sparse`), while keeping
//! `unmap_shared` on `unmap_range(..., |_| false)` so desktop shared-frame teardown
//! never restores sparse PTEs.

const NVK_V3_FIXTURE_SRC: &str = include_str!("../servers/sexgpu-nv/src/nvk_v3_fixture.rs");

fn extract_fn<'a>(src: &'a str, needle: &str) -> &'a str {
    let start = src
        .find(needle)
        .unwrap_or_else(|| panic!("missing function signature `{needle}`"));
    let rest = &src[start..];
    let body_start = rest.find('{').expect("function body start");
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escape = false;
    for (i, ch) in rest[body_start..].char_indices() {
        if in_str {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return &rest[..body_start + i + 1];
                }
            }
            _ => {}
        }
    }
    panic!("unclosed function `{needle}`");
}

#[test]
fn all_pin_backed_vas_paths_use_pinned_interval_skipping_apis() {
    let unbind_fn = extract_fn(NVK_V3_FIXTURE_SRC, "fn unbind(&mut self");
    assert!(
        unbind_fn.contains(".unmap_range_pinned("),
        "ServiceGpu::unbind must use DynamicVas::unmap_range_pinned"
    );
    assert!(
        !unbind_fn.contains(".unmap_range("),
        "ServiceGpu::unbind must not fall back to per-page unmap_range"
    );

    let sparse_fn = extract_fn(NVK_V3_FIXTURE_SRC, "fn sparse(&mut self");
    assert!(
        sparse_fn.contains(".apply_sparse_pinned("),
        "ServiceGpu::sparse must use DynamicVas::apply_sparse_pinned"
    );
    assert!(
        !sparse_fn.contains(".apply_sparse("),
        "ServiceGpu::sparse must not fall back to per-page apply_sparse"
    );

    let close_fn = extract_fn(NVK_V3_FIXTURE_SRC, "fn close_session(");
    assert!(
        close_fn.contains(".apply_sparse_pinned("),
        "Service::close_session must use DynamicVas::apply_sparse_pinned"
    );
    assert!(
        close_fn.contains(".unmap_range_pinned("),
        "Service::close_session must use DynamicVas::unmap_range_pinned"
    );
    assert!(
        !close_fn.contains(".apply_sparse(") && !close_fn.contains(".unmap_range("),
        "Service::close_session must not fall back to per-page sparse/unmap closures"
    );

    let frame_back_fn = extract_fn(NVK_V3_FIXTURE_SRC, "pub(super) fn frame_back(");
    assert!(
        frame_back_fn.contains(".unmap_range_pinned("),
        "Service::frame_back must use DynamicVas::unmap_range_pinned"
    );
    assert!(
        !frame_back_fn.contains(".unmap_range("),
        "Service::frame_back must not fall back to per-page unmap_range"
    );
}

#[test]
fn no_per_page_pin_probing_closures_remain_in_nvk_v3_fixture() {
    assert_eq!(
        NVK_V3_FIXTURE_SRC.matches(".apply_sparse_pinned(").count(),
        2,
        "expected 2 apply_sparse_pinned call sites (sparse + close_session)"
    );
    assert_eq!(
        NVK_V3_FIXTURE_SRC.matches(".unmap_range_pinned(").count(),
        3,
        "expected 3 unmap_range_pinned call sites (unbind + close_session + frame_back)"
    );
    assert_eq!(
        NVK_V3_FIXTURE_SRC.matches(".apply_sparse(").count(),
        0,
        "no legacy per-page apply_sparse calls should remain in nvk_v3_fixture.rs"
    );
    // Only `unmap_shared` should call `unmap_range`, using `|_| false` (never sparse-restoring).
    assert_eq!(
        NVK_V3_FIXTURE_SRC.matches(".unmap_range(").count(),
        1,
        "only unmap_shared should call unmap_range"
    );
    let unmap_shared_fn = extract_fn(NVK_V3_FIXTURE_SRC, "pub(super) fn unmap_shared(");
    assert!(
        unmap_shared_fn.contains(".unmap_range(bar0, clock, va, bytes / PAGE, |_| false)"),
        "unmap_shared must keep explicit `|_| false` non-sparse unmap semantics"
    );
    assert!(
        !NVK_V3_FIXTURE_SRC.contains("pins.is_sparse("),
        "no per-page pins.is_sparse closure probes should remain in nvk_v3_fixture.rs"
    );
}
