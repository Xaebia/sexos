// SPDX-License-Identifier: GPL-3.0-only
//! Host regression tests for idle timer cuts in `prelude.js`:
//! - `IntersectionObserver` does not reschedule a permanent 100 ms `ioSweep` timer.
//! - `IntersectionObserver` still fires on initial `observe()`, DOM mutation, scroll, and resize.
//! - Pending zero-size observed elements retry up to 1000 ms, then stop.
//! - `requestAnimationFrame` is gated to >= 16 ms between frames instead of running at 500 Hz.
use std::cell::Cell;
use sex_js::{Document, Limits, Script};

thread_local! {
    static TEST_NOW_MS: Cell<u64> = const { Cell::new(0) };
}

fn test_clock() -> u64 {
    TEST_NOW_MS.with(|c| c.get().saturating_mul(1_000_000))
}

fn set_now_ms(ms: u64) {
    TEST_NOW_MS.with(|c| c.set(ms));
}

fn make_doc(html: &str, viewport: (i32, i32)) -> Script<Document> {
    set_now_ms(0);
    let dom = sex_html::parse::parse(html);
    let doc = Document::new(dom, "https://example.test/", viewport, test_clock);
    Script::new(doc, Limits::default()).unwrap()
}

fn set_box(script: &mut Script<Document>, selector_tag: &str, rect: (i32, i32, i32, i32)) {
    let page = script.page_mut();
    let max_node = page.dom.nodes.len();
    if page.rects.len() < max_node {
        page.rects.resize(max_node, None);
    }
    for id in 0..max_node {
        if page.dom.tag(id) == Some(selector_tag) {
            page.rects[id] = Some(rect);
        }
    }
}

fn set_id_box(script: &mut Script<Document>, elem_id: &str, rect: (i32, i32, i32, i32)) {
    let page = script.page_mut();
    let max_node = page.dom.nodes.len();
    if page.rects.len() < max_node {
        page.rects.resize(max_node, None);
    }
    for id in 0..max_node {
        if page.dom.attr(id, "id") == Some(elem_id) {
            page.rects[id] = Some(rect);
        }
    }
}

fn eval_str(script: &mut Script<Document>, expr: &str) -> String {
    script.page_mut().log.clear();
    script.eval(&format!("console.log({expr});"), "check.js").unwrap();
    script.page_mut().log.pop().map(|(_, s)| s).unwrap_or_default()
}

fn next_timer(script: &mut Script<Document>) -> i32 {
    eval_str(script, "window.__sx_dispatch('next-timer')").parse().unwrap()
}

#[test]
fn io_sweep_stops_after_initial_observe_on_idle_page() {
    let mut js = make_doc("<html><body><div id='t'></div></body></html>", (800, 600));
    set_box(&mut js, "html", (0, 0, 800, 1200));
    set_id_box(&mut js, "t", (0, 10, 100, 50));

    js.eval(
        "globalThis.hits = []; \
         const io = new IntersectionObserver(es => { for (const e of es) hits.push(e.isIntersecting ? 1 : 0); }); \
         io.observe(document.getElementById('t'));",
        "test.js",
    )
    .unwrap();

    // Observe scheduled an immediate sweep.
    assert_eq!(next_timer(&mut js), 0);
    // First tick runs ioSweep, reports entry, and leaves NO forever 100 ms timer.
    assert_eq!(js.dispatch("tick").unwrap(), -1);
    assert_eq!(next_timer(&mut js), -1);
    assert_eq!(eval_str(&mut js, "hits.join(',')"), "1");
}

#[test]
fn io_fires_on_mutation_scroll_and_resize_then_goes_quiet() {
    let mut js = make_doc("<html><body><div id='t'></div></body></html>", (800, 400));
    set_box(&mut js, "html", (0, 0, 800, 1600));
    set_id_box(&mut js, "t", (0, 800, 100, 50));

    js.eval(
        "globalThis.hits = []; \
         globalThis.io = new IntersectionObserver(es => { for (const e of es) hits.push(e.isIntersecting ? 1 : 0); }); \
         io.observe(document.getElementById('t'));",
        "test.js",
    )
    .unwrap();

    // Initial observe: below viewport -> false, then idle.
    assert_eq!(js.dispatch("tick").unwrap(), -1);
    assert_eq!(eval_str(&mut js, "hits.join(',')"), "0");

    // Simulate DOM mutation bringing element into view.
    set_id_box(&mut js, "t", (0, 50, 100, 50));
    js.eval("document.getElementById('t').setAttribute('data-moved', '1');", "mut.js")
        .unwrap();
    assert_eq!(next_timer(&mut js), 0);
    assert_eq!(js.dispatch("tick").unwrap(), -1);
    assert_eq!(eval_str(&mut js, "hits.join(',')"), "0,1");

    // Simulate scroll moving element back out of view.
    set_id_box(&mut js, "t", (0, 700, 100, 50));
    js.dispatch("scroll\t200").unwrap();
    assert_eq!(next_timer(&mut js), 0);
    assert_eq!(js.dispatch("tick").unwrap(), -1);
    assert_eq!(eval_str(&mut js, "hits.join(',')"), "0,1,0");

    // Simulate resize expanding viewport so element enters view again.
    js.page_mut().viewport = (800, 900);
    js.dispatch("resize").unwrap();
    assert_eq!(next_timer(&mut js), 0);
    assert_eq!(js.dispatch("tick").unwrap(), -1);
    assert_eq!(eval_str(&mut js, "hits.join(',')"), "0,1,0,1");
}

#[test]
fn io_pending_zero_size_retries_until_1000ms_then_stops() {
    let mut js = make_doc("<html><body><div id='t'></div></body></html>", (800, 600));
    set_box(&mut js, "html", (0, 0, 800, 1200));
    set_id_box(&mut js, "t", (0, 0, 0, 0));

    js.eval(
        "globalThis.hits = 0; \
         const io = new IntersectionObserver(es => { hits += es.length; }); \
         io.observe(document.getElementById('t'));",
        "test.js",
    )
    .unwrap();

    // First sweep at t=0 waits up to 100 ms because the page is laid out and element is 0x0.
    assert_eq!(js.dispatch("tick").unwrap(), 100);
    assert_eq!(eval_str(&mut js, "hits"), "0");

    // At t=950 ms, remaining wait is capped at 50 ms.
    set_now_ms(950);
    assert_eq!(js.dispatch("tick").unwrap(), 50);
    assert_eq!(eval_str(&mut js, "hits"), "0");

    // At t=1000 ms, fires once and stops scheduling forever.
    set_now_ms(1000);
    assert_eq!(js.dispatch("tick").unwrap(), -1);
    assert_eq!(eval_str(&mut js, "hits"), "1");
}

#[test]
fn io_disconnect_cancels_pending_timer() {
    let mut js = make_doc("<html><body><div id='t'></div></body></html>", (800, 600));
    js.eval(
        "const io = new IntersectionObserver(() => {}); \
         io.observe(document.getElementById('t')); \
         io.disconnect();",
        "test.js",
    )
    .unwrap();
    assert_eq!(next_timer(&mut js), -1);
}

#[test]
fn raf_does_not_fire_twice_within_16ms() {
    let mut js = make_doc("<html><body></body></html>", (800, 600));
    js.eval(
        "globalThis.frames = 0; \
         function step() { frames++; requestAnimationFrame(step); } \
         requestAnimationFrame(step);",
        "raf.js",
    )
    .unwrap();

    // First frame runs immediately at t=0 and asks for next frame in 16 ms.
    assert_eq!(next_timer(&mut js), 0);
    assert_eq!(js.dispatch("tick").unwrap(), 16);
    assert_eq!(eval_str(&mut js, "frames"), "1");

    // Waking 2 ms later (e.g. from network polling) must NOT fire rAF again.
    set_now_ms(2);
    assert_eq!(js.dispatch("tick").unwrap(), 14);
    assert_eq!(eval_str(&mut js, "frames"), "1");

    // Waking at 15 ms still waits 1 ms.
    set_now_ms(15);
    assert_eq!(js.dispatch("tick").unwrap(), 1);
    assert_eq!(eval_str(&mut js, "frames"), "1");

    // At 16 ms the second frame fires and schedules the third for t=32.
    set_now_ms(16);
    assert_eq!(js.dispatch("tick").unwrap(), 16);
    assert_eq!(eval_str(&mut js, "frames"), "2");
}

#[test]
fn set_timeout_0_runs_while_raf_waits_remaining_ms() {
    let mut js = make_doc("<html><body></body></html>", (800, 600));
    js.eval(
        "globalThis.raf = 0; globalThis.to = 0; \
         requestAnimationFrame(() => { raf++; requestAnimationFrame(() => { raf++; }); });",
        "mix.js",
    )
    .unwrap();

    // First frame runs at t=0; next frame waits 16 ms.
    assert_eq!(js.dispatch("tick").unwrap(), 16);
    assert_eq!(eval_str(&mut js, "raf"), "1");

    // At t=4 ms, schedule setTimeout(0). nextTimer must be 0, timer runs, rAF waits 12 ms.
    set_now_ms(4);
    js.eval("setTimeout(() => { to++; }, 0);", "t0.js").unwrap();
    assert_eq!(next_timer(&mut js), 0);
    assert_eq!(js.dispatch("tick").unwrap(), 12);
    assert_eq!(eval_str(&mut js, "to + ',' + raf"), "1,1");
}

#[test]
fn cancel_animation_frame_returns_minus_one() {
    let mut js = make_doc("<html><body></body></html>", (800, 600));
    js.eval("const id = requestAnimationFrame(() => {}); cancelAnimationFrame(id);", "c.js")
        .unwrap();
    assert_eq!(next_timer(&mut js), -1);
    assert_eq!(js.dispatch("tick").unwrap(), -1);
}

#[test]
fn io_dirty_preempts_pending_100ms_wait_timer_and_survives_wrapped_set_timeout() {
    let mut js = make_doc(
        "<html><body><div id='a'></div><div id='b'></div></body></html>",
        (800, 600),
    );
    set_box(&mut js, "html", (0, 0, 800, 1200));
    set_id_box(&mut js, "a", (0, 0, 0, 0));
    set_id_box(&mut js, "b", (0, 10, 100, 50));

    js.eval(
        "window.setTimeout = () => 999999; \
         globalThis.hits = []; \
         globalThis.io = new IntersectionObserver(es => { for (const e of es) hits.push(e.target.id); }); \
         io.observe(document.getElementById('a'));",
        "preempt.js",
    )
    .unwrap();

    // First sweep leaves a 100 ms pending retry for 0x0 #a.
    assert_eq!(js.dispatch("tick").unwrap(), 100);
    assert_eq!(eval_str(&mut js, "hits.join(',')"), "");

    // Observing #b (or any ioDirty) must pull the pending 100 ms timer forward to 0 ms.
    set_now_ms(10);
    js.eval("io.observe(document.getElementById('b'));", "b.js").unwrap();
    assert_eq!(next_timer(&mut js), 0);
    assert_eq!(js.dispatch("tick").unwrap(), 100);
    assert_eq!(eval_str(&mut js, "hits.join(',')"), "b");

    // disconnect() cancels the private timer even though window.setTimeout was wrapped.
    js.eval("io.disconnect();", "disc.js").unwrap();
    assert_eq!(next_timer(&mut js), -1);
}

#[test]
fn io_adopted_stylesheets_triggers_sweep() {
    let mut js = make_doc("<html><body><div id='t'></div></body></html>", (800, 600));
    set_box(&mut js, "html", (0, 0, 800, 1600));
    set_id_box(&mut js, "t", (0, 900, 100, 50));

    js.eval(
        "globalThis.hits = []; \
         const io = new IntersectionObserver(es => { for (const e of es) hits.push(e.isIntersecting ? 1 : 0); }); \
         io.observe(document.getElementById('t'));",
        "adopted.js",
    )
    .unwrap();
    assert_eq!(js.dispatch("tick").unwrap(), -1);
    assert_eq!(eval_str(&mut js, "hits.join(',')"), "0");

    // Adopting a constructed sheet and replacing its rule both mark IO dirty.
    set_id_box(&mut js, "t", (0, 50, 100, 50));
    js.eval(
        "globalThis.sheet = new CSSStyleSheet(); \
         sheet.replaceSync('#t { top: 50px; }'); \
         document.adoptedStyleSheets = [sheet];",
        "adopt.js",
    )
    .unwrap();
    assert_eq!(next_timer(&mut js), 0);
    assert_eq!(js.dispatch("tick").unwrap(), -1);
    assert_eq!(eval_str(&mut js, "hits.join(',')"), "0,1");

    set_id_box(&mut js, "t", (0, 900, 100, 50));
    js.eval("sheet.replaceSync('#t { top: 900px; }');", "replace.js").unwrap();
    assert_eq!(next_timer(&mut js), 0);
    assert_eq!(js.dispatch("tick").unwrap(), -1);
    assert_eq!(eval_str(&mut js, "hits.join(',')"), "0,1,0");
}

#[test]
fn layout_dispatch_returns_1_only_when_observing_and_schedules_sweep() {
    let mut js = make_doc("<html><body><div id='t'></div></body></html>", (800, 600));
    set_box(&mut js, "html", (0, 0, 800, 1600));
    set_id_box(&mut js, "t", (0, 900, 100, 50));

    // Without any IntersectionObserver, layout returns 0 and schedules nothing.
    assert_eq!(js.dispatch("layout").unwrap(), 0);
    assert_eq!(next_timer(&mut js), -1);

    js.eval(
        "globalThis.hits = []; \
         const io = new IntersectionObserver(es => { for (const e of es) hits.push(e.isIntersecting ? 1 : 0); }); \
         io.observe(document.getElementById('t'));",
        "obs.js",
    )
    .unwrap();
    assert_eq!(js.dispatch("tick").unwrap(), -1);
    assert_eq!(eval_str(&mut js, "hits.join(',')"), "0");

    // Host relayout updates boxes without JS mutation and dispatches "layout".
    set_id_box(&mut js, "t", (0, 20, 100, 50));
    assert_eq!(js.dispatch("layout").unwrap(), 1);
    assert_eq!(next_timer(&mut js), 0);
    assert_eq!(js.dispatch("tick").unwrap(), -1);
    assert_eq!(eval_str(&mut js, "hits.join(',')"), "0,1");
}
