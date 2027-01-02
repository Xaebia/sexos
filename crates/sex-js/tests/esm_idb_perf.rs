// SPDX-License-Identifier: GPL-3.0-only
//! Integration, edge-case hardening, and performance benchmark suite for
//! `sex_js::es_modules` and `sex_js::idb_store`.

use core::hint::black_box;
use sex_js::es_modules::{
    parse_module_source, BindingValue, ImportKind, ImportMap, ModuleError, ModuleGraph, ModuleId,
};
use sex_js::idb_store::{
    IdbEngine, IdbError, IdbKey, IdbRecord, IndexSpec, KeyRange, ObjectStore, ObjectStoreOptions,
    TransactionMode,
};
use std::time::Instant;

// ============================================================================
// ES2022 Module Graph Correctness & Adversarial Edge-Case Tests
// ============================================================================

#[test]
fn esm_large_graph_diamonds_barrels_cycles_and_topological_invariants() {
    let mut graph = ModuleGraph::new();
    let mut imap = ImportMap::new();
    imap.insert("std-math", "/vendor/math.js");
    imap.insert("@pkg/", "/packages/");
    imap.insert("@pkg/ui/", "/packages/ui-v2/");
    graph.set_import_map(imap).unwrap();

    // Base vendor leaf
    let math = graph
        .add_module("/vendor/math.js", "export const PI = 3; export default 314;")
        .unwrap();

    // 40 leaf modules under /packages/ui-v2/
    let mut leaves = Vec::new();
    for i in 0..40 {
        let url = format!("/packages/ui-v2/leaf_{i}.js");
        let src = format!(
            "// leaf {i}\nimport {{ PI }} from \"std-math\";\nexport const v_{i} = PI + {i};\nexport default {i};\n"
        );
        leaves.push(graph.add_module(url, src).unwrap());
    }

    // 4 barrel modules re-exporting 10 leaves each via `export *`
    let mut barrels = Vec::new();
    for b in 0..4 {
        let mut src = String::new();
        for j in 0..10 {
            let idx = b * 10 + j;
            src.push_str(&format!("export * from \"./leaf_{idx}.js\";\n"));
        }
        let url = format!("/packages/ui-v2/barrel_{b}.js");
        barrels.push(graph.add_module(url, src).unwrap());
    }

    // Master barrel re-exporting all 4 barrels + a namespace re-export
    let master_barrel = graph
        .add_module(
            "/packages/ui-v2/index.js",
            r#"
            export * from "./barrel_0.js";
            export * from "./barrel_1.js";
            export * from "./barrel_2.js";
            export * from "./barrel_3.js";
            export * as mathNs from "std-math";
            "#,
        )
        .unwrap();

    // 5-module cycle depending on master barrel
    let mut cycle_ids = Vec::new();
    for c in 0..5 {
        let next = (c + 1) % 5;
        let url = format!("/packages/cycle_{c}.js");
        let src = format!(
            "import {{ c_{next} }} from \"./cycle_{next}.js\";\n\
             import {{ v_{c}, mathNs }} from \"@pkg/ui/index.js\";\n\
             export let c_{c} = {c};\n"
        );
        cycle_ids.push(graph.add_module(url, src).unwrap());
    }

    // 100 consumer modules forming a layered diamond DAG on top
    for layer in 0..10 {
        for slot in 0..10 {
            let id = layer * 10 + slot;
            let url = format!("/app/mod_{id}.js");
            let src = if layer == 0 {
                format!(
                    "import {{ c_{cyc} }} from \"@pkg/cycle_{cyc}.js\";\n\
                     import {{ v_{leaf} }} from \"@pkg/ui/index.js\";\n\
                     export const out_{id} = c_{cyc} + v_{leaf};\n",
                    cyc = slot % 5,
                    leaf = slot % 40
                )
            } else {
                let p1 = (layer - 1) * 10 + slot;
                let p2 = (layer - 1) * 10 + ((slot + 1) % 10);
                format!(
                    "import {{ out_{p1} }} from \"./mod_{p1}.js\";\n\
                     import {{ out_{p2} }} from \"./mod_{p2}.js\";\n\
                     export const out_{id} = out_{p1} + out_{p2};\n"
                )
            };
            graph.add_module(url, src).unwrap();
        }
    }

    let order = graph.link_and_freeze().unwrap().to_vec();
    assert_eq!(order.len(), graph.len());
    assert!(graph.has_cycles());

    // Build position map and verify strict topological order across distinct SCCs.
    let mut pos = vec![0usize; graph.len()];
    for (idx, &mid) in order.iter().enumerate() {
        pos[mid.index()] = idx;
    }
    for i in 0..graph.len() {
        let m = graph.module(ModuleId(i as u32)).unwrap();
        for &dep in &m.dependencies {
            let dep_mod = graph.module(dep).unwrap();
            if m.scc_id != dep_mod.scc_id {
                assert!(
                    pos[dep.index()] < pos[m.id.index()],
                    "dependency {} must evaluate before {}",
                    dep_mod.url,
                    m.url
                );
            }
        }
    }

    // All 5 cycle modules share one SCC; master barrel & math are in separate SCCs before them.
    let cyc_scc = graph.module(cycle_ids[0]).unwrap().scc_id;
    for &cid in &cycle_ids {
        assert_eq!(graph.module(cid).unwrap().scc_id, cyc_scc);
        assert!(pos[master_barrel.index()] < pos[cid.index()]);
        assert!(pos[math.index()] < pos[cid.index()]);
    }

    // Verify transitive star re-export + namespace re-export resolution.
    let c0 = graph.module(cycle_ids[0]).unwrap();
    let v0 = c0.resolve_import("v_0").unwrap();
    assert_eq!(v0.target_module, leaves[0]);
    assert_eq!(v0.target_export, "v_0");
    assert!(!v0.is_live_cyclic);

    let ns = c0.resolve_import("mathNs").unwrap();
    assert_eq!(ns.target_module, math);
    assert!(ns.is_namespace);
    assert_eq!(ns.target_export, "*");

    let cyc_bind = c0.resolve_import("c_1").unwrap();
    assert_eq!(cyc_bind.target_module, cycle_ids[1]);
    assert!(cyc_bind.is_live_cyclic);

    // Live binding updates visible across the 5-cycle.
    let mut store = graph.create_live_store().unwrap();
    assert_eq!(store.read_resolved(cyc_bind), Some(&BindingValue::Uninitialized));
    store.set(cycle_ids[1], "c_1", BindingValue::Int(777));
    assert_eq!(store.read_resolved(cyc_bind), Some(&BindingValue::Int(777)));
}

#[test]
fn esm_circular_star_reexports_diamond_and_default_exclusion() {
    // 1. Mutual `export *` cycle where export exists in one side and another is missing.
    {
        let mut g = ModuleGraph::new();
        let a = g
            .add_module("/a.js", "export * from './b.js'; export const fromA = 1;")
            .unwrap();
        let b = g
            .add_module("/b.js", "export * from './a.js'; export const fromB = 2;")
            .unwrap();
        let c = g
            .add_module("/c.js", "import { fromA, fromB } from './a.js';")
            .unwrap();
        g.link().unwrap();
        assert_eq!(
            g.module(c).unwrap().resolve_import("fromA").unwrap().target_module,
            a
        );
        assert_eq!(
            g.module(c).unwrap().resolve_import("fromB").unwrap().target_module,
            b
        );
    }

    // 2. Mutual `export *` cycle missing export terminates cleanly with MissingExport.
    {
        let mut g = ModuleGraph::new();
        g.add_module("/a.js", "export * from './b.js';").unwrap();
        g.add_module("/b.js", "export * from './a.js';").unwrap();
        g.add_module("/c.js", "import { ghost } from './a.js';")
            .unwrap();
        assert!(matches!(
            g.link(),
            Err(ModuleError::MissingExport { ref name, .. }) if name == "ghost"
        ));
    }

    // 3. Diamond `export *` to the SAME canonical binding is NOT ambiguous.
    {
        let mut g = ModuleGraph::new();
        let root = g.add_module("/root.js", "export const shared = 42;").unwrap();
        g.add_module("/left.js", "export * from './root.js';").unwrap();
        g.add_module("/right.js", "export * from './root.js';").unwrap();
        g.add_module("/hub.js", "export * from './left.js'; export * from './right.js';")
            .unwrap();
        let entry = g
            .add_module("/entry.js", "import { shared } from './hub.js';")
            .unwrap();
        g.link().unwrap();
        let b = g.module(entry).unwrap().resolve_import("shared").unwrap();
        assert_eq!(b.target_module, root);
        assert_eq!(b.target_export, "shared");
    }

    // 4. Local export shadows ambiguous `export *` per ES2022 §16.2.1.6.3.
    {
        let mut g = ModuleGraph::new();
        g.add_module("/a.js", "export const x = 1;").unwrap();
        g.add_module("/b.js", "export const x = 2;").unwrap();
        let hub = g
            .add_module(
                "/hub.js",
                "export * from './a.js'; export * from './b.js'; export const x = 99;",
            )
            .unwrap();
        let entry = g
            .add_module("/entry.js", "import { x } from './hub.js';")
            .unwrap();
        g.link().unwrap();
        assert_eq!(
            g.module(entry).unwrap().resolve_import("x").unwrap().target_module,
            hub
        );
    }

    // 5. `export *` never forwards `"default"`.
    {
        let mut g = ModuleGraph::new();
        g.add_module("/leaf.js", "export default 123;").unwrap();
        g.add_module("/re.js", "export * from './leaf.js';").unwrap();
        g.add_module("/entry.js", "import d from './re.js';").unwrap();
        assert_eq!(
            g.link(),
            Err(ModuleError::MissingExport {
                module: String::from("/re.js"),
                name: String::from("default"),
            })
        );
    }

    // 6. Self-import marks live-cyclic for named, default, and namespace imports.
    {
        let mut g = ModuleGraph::new();
        let s = g
            .add_module(
                "/self.js",
                "import * as selfNs from './self.js'; import { val } from './self.js'; export let val = 1;",
            )
            .unwrap();
        g.link().unwrap();
        assert!(g.has_cycles());
        let rec = g.module(s).unwrap();
        assert!(rec.resolve_import("selfNs").unwrap().is_live_cyclic);
        assert!(rec.resolve_import("val").unwrap().is_live_cyclic);
    }
}

#[test]
fn esm_utf8_identifiers_comments_import_map_and_invalid_specifiers() {
    // Multi-byte UTF-8 identifiers and strings must survive comment stripping intact.
    let src = r#"
        // comment with café and 日本語
        import { café as 珈琲, λ } from "./utf8_модуль.js";
        /* block comment with // inside and "quotes" */
        export const url = "https://example.com//not-a-comment/*nope*/";
        export const résumé = 42;
        import("./dynamic.js");
        const meta = import.meta.url;
    "#;
    let (imports, exports) = parse_module_source(src).unwrap();
    assert_eq!(imports.len(), 2);
    assert_eq!(imports[0].specifier, "./utf8_модуль.js");
    assert_eq!(
        imports[0].kind,
        ImportKind::Named {
            imported: String::from("café"),
            local: String::from("珈琲"),
        }
    );
    assert_eq!(
        imports[1].kind,
        ImportKind::Named {
            imported: String::from("λ"),
            local: String::from("λ"),
        }
    );
    assert_eq!(exports.len(), 2);
    assert_eq!(exports[0].exported_name, "url");
    assert_eq!(exports[1].exported_name, "résumé");

    // ImportMap longest-prefix precedence and exact match priority.
    let mut imap = ImportMap::new();
    imap.insert("@app/", "/v1/");
    imap.insert("@app/ui/", "/v2/ui/");
    imap.insert("@app/ui/button.js", "/special/btn.js");
    imap.insert("react", "https://cdn.local/react.js");

    assert_eq!(
        imap.lookup("@app/ui/button.js").as_deref(),
        Some("/special/btn.js")
    );
    assert_eq!(
        imap.lookup("@app/ui/modal.js").as_deref(),
        Some("/v2/ui/modal.js")
    );
    assert_eq!(
        imap.lookup("@app/core/store.js").as_deref(),
        Some("/v1/core/store.js")
    );
    assert_eq!(
        imap.lookup("react").as_deref(),
        Some("https://cdn.local/react.js")
    );
    assert_eq!(imap.lookup("react-dom"), None);
    assert_eq!(imap.lookup("./local.js"), None);
    assert_eq!(imap.lookup(""), None);

    // Invalid/bare specifiers return UnresolvedSpecifier cleanly.
    let g = ModuleGraph::new();
    assert!(matches!(
        g.resolve_specifier("/src/a.js", ""),
        Err(ModuleError::UnresolvedSpecifier { .. })
    ));
    assert!(matches!(
        g.resolve_specifier("/src/a.js", "unmapped-bare"),
        Err(ModuleError::UnresolvedSpecifier { .. })
    ));
    assert_eq!(
        g.resolve_specifier("https://host.test/a/b/c.js", "../../x//./y.js")
            .unwrap(),
        "https://host.test/x/y.js"
    );
    assert_eq!(
        g.resolve_specifier("https://host.test/a/b/c.js", "/root/z.js")
            .unwrap(),
        "https://host.test/root/z.js"
    );
}

#[test]
fn esm_deep_chain_iterative_tarjan_no_stack_overflow() {
    // 2,500-module linear dependency chain would risk stack overflow in recursive Tarjan
    // under small stacks; iterative Tarjan handles it cleanly.
    const DEPTH: usize = 2_500;
    let mut g = ModuleGraph::new();
    g.add_module("/m0.js", "export const v = 0;").unwrap();
    for i in 1..DEPTH {
        let prev = i - 1;
        g.add_module(
            format!("/m{i}.js"),
            format!("import {{ v }} from \"./m{prev}.js\"; export const v = {i};"),
        )
        .unwrap();
    }
    let order = g.link().unwrap();
    assert_eq!(order.len(), DEPTH);
    assert_eq!(order[0], ModuleId(0));
    assert_eq!(order[DEPTH - 1], ModuleId((DEPTH - 1) as u32));
    assert!(!g.has_cycles());
}

// ============================================================================
// IndexedDB B-Tree Store Correctness & Adversarial Edge-Case Tests
// ============================================================================

#[test]
fn idb_nan_nested_array_keys_and_empty_key_ranges_never_panic() {
    // Direct NaN and nested-array NaN keys rejected on write & bound construction.
    assert_eq!(IdbKey::number(f64::NAN), Err(IdbError::InvalidKey));
    assert_eq!(IdbKey::number(-0.0).unwrap(), IdbKey::number(0.0).unwrap());

    let nested_nan = IdbKey::array(vec![
        IdbKey::int(1),
        IdbKey::array(vec![IdbKey::Number(f64::NAN)]),
    ]);
    let mut store = ObjectStore::new("t", ObjectStoreOptions::new().with_auto_increment(true));
    assert_eq!(
        store.put(Some(IdbKey::Number(f64::NAN)), IdbRecord::from_text("x")),
        Err(IdbError::InvalidKey)
    );
    assert_eq!(
        store.put(Some(nested_nan.clone()), IdbRecord::from_text("x")),
        Err(IdbError::InvalidKey)
    );
    assert_eq!(
        store.add(Some(nested_nan.clone()), IdbRecord::from_text("x")),
        Err(IdbError::InvalidKey)
    );

    // Raw NaN keys (including mixed-sign & payload variants) satisfy strict total order.
    let vals = [
        -f64::NAN,
        f64::NEG_INFINITY,
        -0.0,
        0.0,
        f64::INFINITY,
        f64::NAN,
        f64::from_bits(0x7ff8_0000_0000_0001),
        f64::from_bits(0xfff8_0000_0000_0002),
    ];
    let keys: Vec<IdbKey> = vals.iter().map(|&v| IdbKey::Number(v)).collect();
    for a in &keys {
        assert_eq!(a.cmp(a), core::cmp::Ordering::Equal);
        for b in &keys {
            assert_eq!(a.cmp(b), b.cmp(a).reverse());
            assert_eq!(a == b, a.cmp(b) == core::cmp::Ordering::Equal);
            for c in &keys {
                if a.cmp(b) != core::cmp::Ordering::Greater
                    && b.cmp(c) != core::cmp::Ordering::Greater
                {
                    assert_ne!(a.cmp(c), core::cmp::Ordering::Greater);
                }
                if a.cmp(b) == core::cmp::Ordering::Less
                    && b.cmp(c) == core::cmp::Ordering::Less
                {
                    assert_eq!(a.cmp(c), core::cmp::Ordering::Less);
                }
            }
        }
    }
    let mut sorted = keys.clone();
    sorted.sort_unstable();
    assert_eq!(sorted[0], IdbKey::Number(f64::NEG_INFINITY));
    assert_eq!(sorted[1], IdbKey::Number(0.0));
    assert_eq!(sorted[2], IdbKey::Number(0.0));
    assert_eq!(sorted[3], IdbKey::Number(f64::INFINITY));
    for tail in &sorted[4..] {
        assert_eq!(tail.cmp(&IdbKey::Number(f64::NAN)), core::cmp::Ordering::Equal);
    }
    assert_eq!(
        KeyRange::bound(IdbKey::Number(f64::NAN), IdbKey::int(1), false, false),
        Err(IdbError::InvalidKey)
    );
    assert_eq!(
        KeyRange::bound(IdbKey::int(1), nested_nan, false, false),
        Err(IdbError::InvalidKey)
    );

    // Seed valid rows + secondary index; verify manually constructed empty KeyRange::Bound
    // NEVER panics in BTreeMap::range across all query & delete paths.
    store
        .create_index(IndexSpec::new("by_k", "k", false, false))
        .unwrap();
    for i in 1..=10 {
        store
            .put(
                Some(IdbKey::int(i)),
                IdbRecord::from_text("ok").with_index_key("k", IdbKey::int(i * 10)),
            )
            .unwrap();
    }
    // NaN in secondary index key is ignored per W3C IDB spec (record still stored cleanly).
    store
        .put(
            Some(IdbKey::int(11)),
            IdbRecord::from_text("nan-idx").with_index_key("k", IdbKey::Number(f64::NAN)),
        )
        .unwrap();
    assert_eq!(store.count(None), 11);
    assert_eq!(store.index_count("by_k", None).unwrap(), 10);

    let inverted = KeyRange::Bound {
        lower: IdbKey::int(50),
        upper: IdbKey::int(10),
        lower_open: false,
        upper_open: false,
    };
    let eq_open = KeyRange::Bound {
        lower: IdbKey::int(5),
        upper: IdbKey::int(5),
        lower_open: true,
        upper_open: false,
    };
    let eq_both_open = KeyRange::Bound {
        lower: IdbKey::int(5),
        upper: IdbKey::int(5),
        lower_open: true,
        upper_open: true,
    };

    for empty_r in [&inverted, &eq_open, &eq_both_open] {
        assert!(!empty_r.contains(&IdbKey::int(5)));
        assert!(store.get_all(Some(empty_r)).is_empty());
        assert!(store.get_all_keys(Some(empty_r)).is_empty());
        assert_eq!(store.count(Some(empty_r)), 0);
        assert_eq!(store.delete_range(empty_r), 0);
        assert!(store.index_get_all("by_k", Some(empty_r)).unwrap().is_empty());
        assert_eq!(store.index_count("by_k", Some(empty_r)).unwrap(), 0);
    }
    assert_eq!(store.count(None), 11);
}

#[test]
fn idb_multistore_transaction_atomicity_abort_drop_and_version_change() {
    let mut engine = IdbEngine::new();
    let db = engine.open_db("bank", 1).unwrap();

    // Schema setup via VersionChange
    {
        let mut tx = db.transaction(&[], TransactionMode::VersionChange).unwrap();
        tx.create_object_store("accounts", ObjectStoreOptions::new())
            .unwrap();
        tx.create_object_store("audit", ObjectStoreOptions::new().with_auto_increment(true))
            .unwrap();
        tx.create_index("accounts", IndexSpec::new("by_email", "email", true, false))
            .unwrap();
        tx.create_index("accounts", IndexSpec::new("by_role", "roles", false, true))
            .unwrap();

        tx.put(
            "accounts",
            Some(IdbKey::string("a1")),
            IdbRecord::from_text("1000")
                .with_index_key("email", IdbKey::string("a1@bank"))
                .with_index_keys(
                    "roles",
                    vec![IdbKey::string("vip"), IdbKey::string("vip"), IdbKey::string("user")],
                ),
        )
        .unwrap();
        tx.put(
            "accounts",
            Some(IdbKey::string("a2")),
            IdbRecord::from_text("500")
                .with_index_key("email", IdbKey::string("a2@bank"))
                .with_index_keys("roles", vec![IdbKey::string("user")]),
        )
        .unwrap();
        tx.add("audit", None, IdbRecord::from_text("init")).unwrap();
        tx.commit().unwrap();
    }

    // Complex multi-store mutation + clear + delete_range + overwrite -> ABORT must restore EVERYTHING.
    {
        let mut tx = db
            .transaction(&["accounts", "audit"], TransactionMode::ReadWrite)
            .unwrap();
        tx.put(
            "accounts",
            Some(IdbKey::string("a1")),
            IdbRecord::from_text("0")
                .with_index_key("email", IdbKey::string("hacked@bank"))
                .with_index_keys("roles", vec![IdbKey::string("banned")]),
        )
        .unwrap();
        tx.put(
            "accounts",
            Some(IdbKey::string("a3")),
            IdbRecord::from_text("9999")
                .with_index_key("email", IdbKey::string("a3@bank")),
        )
        .unwrap();
        tx.delete("accounts", &IdbKey::string("a2")).unwrap();
        tx.add("audit", None, IdbRecord::from_text("evil")).unwrap();
        tx.clear("audit").unwrap();
        assert_eq!(tx.count("audit", None).unwrap(), 0);
        assert_eq!(tx.count("accounts", None).unwrap(), 2);
        tx.abort();
    }

    // Verify 100% intact state including indexes and auto-increment counter.
    {
        let accounts = db.store("accounts").unwrap();
        assert_eq!(accounts.count(None), 2);
        assert_eq!(accounts.get(&IdbKey::string("a1")).unwrap().payload, b"1000");
        assert_eq!(accounts.get(&IdbKey::string("a2")).unwrap().payload, b"500");
        assert!(accounts.get(&IdbKey::string("a3")).is_none());
        assert_eq!(
            accounts
                .index_get_key("by_email", &IdbKey::string("a1@bank"))
                .unwrap(),
            Some(IdbKey::string("a1"))
        );
        assert_eq!(
            accounts
                .index_get_key("by_email", &IdbKey::string("hacked@bank"))
                .unwrap(),
            None
        );
        assert_eq!(
            accounts
                .index_count("by_role", Some(&KeyRange::only(IdbKey::string("user"))))
                .unwrap(),
            2
        );
        assert_eq!(
            accounts
                .index_count("by_role", Some(&KeyRange::only(IdbKey::string("vip"))))
                .unwrap(),
            1
        );
        let audit = db.store("audit").unwrap();
        assert_eq!(audit.count(None), 1);
        assert_eq!(audit.get(&IdbKey::int(1)).unwrap().payload, b"init");
    }

    // VersionChange creating, deleting, and recreating stores -> IMPLICIT DROP rolls back completely!
    {
        let mut tx = db.transaction(&[], TransactionMode::VersionChange).unwrap();
        tx.create_object_store("temp", ObjectStoreOptions::new())
            .unwrap();
        tx.put("temp", Some(IdbKey::int(1)), IdbRecord::from_text("t"))
            .unwrap();
        tx.delete_object_store("audit").unwrap();
        tx.create_object_store("audit", ObjectStoreOptions::new())
            .unwrap();
        tx.put("audit", Some(IdbKey::int(99)), IdbRecord::from_text("new"))
            .unwrap();
        // drop without commit!
    }
    assert!(db.store("temp").is_none());
    assert_eq!(db.store("audit").unwrap().count(None), 1);
    assert_eq!(
        db.store("audit").unwrap().get(&IdbKey::int(1)).unwrap().payload,
        b"init"
    );

    // Failed `add` due to ConstraintError must NOT advance auto_increment key.
    {
        let mut tx = db
            .transaction(&["audit"], TransactionMode::ReadWrite)
            .unwrap();
        let next_k = tx.add("audit", None, IdbRecord::from_text("second")).unwrap();
        assert_eq!(next_k, IdbKey::int(2));
        // Duplicate explicit key 1 fails without bumping next_auto_key
        assert_eq!(
            tx.add("audit", Some(IdbKey::int(1)), IdbRecord::from_text("dup")),
            Err(IdbError::ConstraintError)
        );
        let third_k = tx.add("audit", None, IdbRecord::from_text("third")).unwrap();
        assert_eq!(third_k, IdbKey::int(3));
        tx.commit().unwrap();
    }
}

// ============================================================================
// Release Performance Benchmarks (`#[ignore]`, min / p50 / p99)
// ============================================================================

fn summarize(mut samples_us: Vec<f64>) -> (f64, f64, f64) {
    samples_us.sort_by(|a, b| a.total_cmp(b));
    let n = samples_us.len();
    let min = samples_us[0];
    let p50 = samples_us[n / 2];
    let p99 = samples_us[(n * 99) / 100];
    (min, p50, p99)
}

fn bench<F: FnMut()>(name: &str, warmup: usize, trials: usize, mut f: F) {
    for _ in 0..warmup {
        f();
    }
    let mut samples = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }
    let (min, p50, p99) = summarize(samples);
    println!("[bench] {name:<44} min={min:9.2}us  p50={p50:9.2}us  p99={p99:9.2}us");
}

fn build_large_esm_sources(num_modules: usize) -> (ImportMap, Vec<(String, String)>) {
    let mut imap = ImportMap::new();
    for i in 0..32 {
        imap.insert(
            format!("pkg-{i}"),
            format!("https://cdn.kaleido.sex/vendor/pkg-{i}/index.js"),
        );
        imap.insert(
            format!("@scope{i}/"),
            format!("https://cdn.kaleido.sex/scopes/s{i}/"),
        );
    }

    let mut mods = Vec::with_capacity(num_modules);
    // 20 vendor leaves
    for i in 0..20 {
        let url = format!("https://cdn.kaleido.sex/vendor/pkg-{i}/index.js");
        let src = format!(
            "// Vendor package {i}\n\
             export const v_{i}_a = {i};\n\
             export const v_{i}_b = {i} * 2;\n\
             export function fn_{i}(x) {{ return x + {i}; }}\n\
             export default function def_{i}() {{ return {i}; }}\n"
        );
        mods.push((url, src));
    }

    // 40 leaf modules under @scope0/
    for i in 0..40 {
        let url = format!("https://cdn.kaleido.sex/scopes/s0/leaf_{i}.js");
        let v = i % 20;
        let src = format!(
            "/* leaf module {i} */\n\
             import def_{v}, {{ v_{v}_a, fn_{v} }} from \"pkg-{v}\";\n\
             export const sym_{i} = fn_{v}(v_{v}_a);\n\
             export let mut_{i} = {i};\n"
        );
        mods.push((url, src));
    }

    // 8 barrel re-export modules (export * from 5 leaves each)
    for b in 0..8 {
        let url = format!("https://cdn.kaleido.sex/scopes/s0/barrel_{b}.js");
        let mut src = String::new();
        for j in 0..5 {
            let idx = b * 5 + j;
            src.push_str(&format!("export * from \"./leaf_{idx}.js\";\n"));
        }
        mods.push((url, src));
    }

    // Master barrel
    {
        let mut src = String::new();
        for b in 0..8 {
            src.push_str(&format!("export * from \"./barrel_{b}.js\";\n"));
        }
        mods.push((
            String::from("https://cdn.kaleido.sex/scopes/s0/index.js"),
            src,
        ));
    }

    // 30-module cyclic SCC
    for c in 0..30 {
        let next = (c + 1) % 30;
        let url = format!("https://cdn.kaleido.sex/app/cyc_{c}.js");
        let src = format!(
            "import {{ cyc_{next} }} from \"./cyc_{next}.js\";\n\
             import {{ sym_{leaf} }} from \"@scope0/index.js\";\n\
             export let cyc_{c} = sym_{leaf};\n",
            leaf = c % 40
        );
        mods.push((url, src));
    }

    // Fill remaining modules up to num_modules as a deep diamond DAG importing barrels + predecessors
    let rem = num_modules.saturating_sub(mods.len());
    for i in 0..rem {
        let url = format!("https://cdn.kaleido.sex/app/m_{i}.js");
        let s1 = i % 40;
        let s2 = (i * 7 + 3) % 40;
        let cyc = i % 30;
        let mut src = format!(
            "// App module {i}\n\
             import {{ sym_{s1}, mut_{s2} }} from \"@scope0/index.js\";\n\
             import {{ cyc_{cyc} }} from \"./cyc_{cyc}.js\";\n"
        );
        if i >= 2 {
            let p1 = i - 1;
            let p2 = i - 2;
            src.push_str(&format!(
                "import {{ app_{p1} }} from \"./m_{p1}.js\";\n\
                 import {{ app_{p2} }} from \"./m_{p2}.js\";\n"
            ));
        }
        src.push_str(&format!(
            "const tmp1 = {i} + 1;\n\
             const tmp2 = tmp1 * 2;\n\
             export const app_{i} = tmp2;\n"
        ));
        mods.push((url, src));
    }

    (imap, mods)
}

#[test]
#[ignore]
fn bench_esm_idb_hot_paths() {
    // ---- ES2022 Module Graph Benchmarks ----
    let (imap, mod_sources) = build_large_esm_sources(520);

    // 1. Parse 520 modules
    bench("1_esm_parse_520_modules", 2, 15, || {
        let mut total = 0usize;
        for (_, src) in &mod_sources {
            let (imps, exps) = parse_module_source(black_box(src)).unwrap();
            total += imps.len() + exps.len();
        }
        black_box(total);
    });

    // 2. Build & link 520-module graph (diamonds, barrels, 30-cycle, 64-entry import map)
    let mut base_graph = ModuleGraph::new();
    base_graph.set_import_map(imap.clone()).unwrap();
    for (url, src) in &mod_sources {
        base_graph.add_module(url.clone(), src.clone()).unwrap();
    }
    bench("2_esm_link_520_graph", 2, 11, || {
        let mut g = base_graph.clone();
        let order = g.link().unwrap();
        black_box(order.len());
    });

    // 3. Specifier resolution (10,000 mixed relative + import-map exact/prefix lookups)
    let mut big_imap = ImportMap::new();
    for i in 0..64 {
        big_imap.insert(format!("lib-{i}"), format!("/vendor/lib-{i}.js"));
        big_imap.insert(format!("@ns{i}/"), format!("/packages/ns{i}/"));
    }
    let mut res_graph = ModuleGraph::new();
    res_graph.set_import_map(big_imap).unwrap();
    let specs = [
        "./sibling.js",
        "../parent/util.js",
        "../../shared/core.js",
        "/root/entry.js",
        "lib-42",
        "@ns37/components/button.js",
        "https://cdn.kaleido.sex/a/b/../c.js",
        "@ns63/deep/nested/mod.js",
    ];
    let base_url = "https://cdn.kaleido.sex/app/features/editor/index.js";
    bench("3_esm_resolve_specifier_10k", 2, 15, || {
        let mut acc = 0usize;
        for i in 0..10_000 {
            let spec = specs[i & 7];
            let r = res_graph
                .resolve_specifier(black_box(base_url), black_box(spec))
                .unwrap();
            acc = acc.wrapping_add(r.len());
        }
        black_box(acc);
    });

    // 4. LiveBindingStore reads (20,000 read_resolved across linked bindings)
    let mut linked_graph = base_graph.clone();
    linked_graph.link_and_freeze().unwrap();
    let mut live_store = linked_graph.create_live_store().unwrap();
    let mut bindings = Vec::new();
    for i in 0..linked_graph.len() {
        let m = linked_graph.module(ModuleId(i as u32)).unwrap();
        for b in m.resolved_imports.values() {
            if !b.is_namespace {
                live_store.set(
                    b.target_module,
                    b.target_export.clone(),
                    BindingValue::Int(i as i64),
                );
                bindings.push(b.clone());
            }
        }
    }
    bench("4_esm_live_binding_reads_20k", 2, 15, || {
        let mut acc = 0i64;
        let blen = bindings.len();
        for i in 0..20_000 {
            if let Some(BindingValue::Int(v)) =
                live_store.read_resolved(black_box(&bindings[i % blen]))
            {
                acc = acc.wrapping_add(*v);
            }
        }
        black_box(acc);
    });

    // ---- IndexedDB B-Tree Store Benchmarks ----

    // Pre-build 2,000 records with unique slug + 3 multi-entry tags
    let records_2k: Vec<(IdbKey, IdbRecord)> = (0..2_000i64)
        .map(|i| {
            let key = IdbKey::int(i);
            let rec = IdbRecord::new(format!("payload-record-{i:06}-body-data").into_bytes())
                .with_index_key("slug", IdbKey::string(format!("slug-{i:06}")))
                .with_index_keys(
                    "tags",
                    vec![
                        IdbKey::string(format!("cat-{}", i % 20)),
                        IdbKey::string(format!("grp-{}", i % 50)),
                        IdbKey::string(format!("tier-{}", i % 5)),
                    ],
                );
            (key, rec)
        })
        .collect();

    // 5. Bulk put 2,000 records with unique + multi-entry secondary indexes
    bench("5_idb_bulk_put_2000_2indexes", 1, 9, || {
        let mut engine = IdbEngine::new();
        let db = engine.open_db("bench", 1).unwrap();
        let mut tx = db.transaction(&[], TransactionMode::VersionChange).unwrap();
        tx.create_object_store("items", ObjectStoreOptions::new())
            .unwrap();
        tx.create_index("items", IndexSpec::new("by_slug", "slug", true, false))
            .unwrap();
        tx.create_index("items", IndexSpec::new("by_tag", "tags", false, true))
            .unwrap();
        for (k, r) in &records_2k {
            tx.put("items", Some(k.clone()), r.clone()).unwrap();
        }
        tx.commit().unwrap();
        black_box(db.store("items").unwrap().count(None));
    });

    // Seed a persistent 2,000-record DB for scan & small-tx benchmarks
    let mut scan_engine = IdbEngine::new();
    {
        let db = scan_engine.open_db("scan_db", 1).unwrap();
        let mut tx = db.transaction(&[], TransactionMode::VersionChange).unwrap();
        tx.create_object_store("items", ObjectStoreOptions::new())
            .unwrap();
        tx.create_index("items", IndexSpec::new("by_slug", "slug", true, false))
            .unwrap();
        tx.create_index("items", IndexSpec::new("by_tag", "tags", false, true))
            .unwrap();
        for (k, r) in &records_2k {
            tx.put("items", Some(k.clone()), r.clone()).unwrap();
        }
        tx.commit().unwrap();
    }

    // 6. Indexed range cursors + primary range scans (500 queries over 2,000 records)
    let slug_ranges: Vec<KeyRange> = (0..50)
        .map(|i| {
            let lo = i * 35;
            let hi = lo + 25;
            KeyRange::bound(
                IdbKey::string(format!("slug-{lo:06}")),
                IdbKey::string(format!("slug-{hi:06}")),
                false,
                false,
            )
            .unwrap()
        })
        .collect();
    let tag_ranges: Vec<KeyRange> = (0..20)
        .map(|i| KeyRange::only(IdbKey::string(format!("cat-{i}"))))
        .collect();
    let pk_ranges: Vec<KeyRange> = (0..50)
        .map(|i| {
            let lo = (i * 35) as i64;
            KeyRange::bound(IdbKey::int(lo), IdbKey::int(lo + 40), false, false).unwrap()
        })
        .collect();

    bench("6_idb_indexed_range_scans_500", 2, 15, || {
        let db = scan_engine.get_db_mut("scan_db").unwrap();
        let tx = db.transaction(&["items"], TransactionMode::ReadOnly).unwrap();
        let mut acc = 0usize;
        for step in 0..500 {
            let r1 = tx
                .index_get_all("items", "by_slug", Some(&slug_ranges[step % 50]))
                .unwrap();
            acc += r1.len();
            let r2 = tx
                .index_get_all("items", "by_tag", Some(&tag_ranges[step % 20]))
                .unwrap();
            acc += r2.len();
            let r3 = tx.get_all("items", Some(&pk_ranges[step % 50])).unwrap();
            acc += r3.len();
            acc += tx
                .index_count("items", "by_tag", Some(&tag_ranges[step % 20]))
                .unwrap();
        }
        tx.commit().unwrap();
        black_box(acc);
    });

    // 7. 200 sequential small ReadWrite transactions (2 puts + 1 get + commit) on 2,000-record indexed store
    let small_update_rec = |i: i64| {
        IdbRecord::new(format!("updated-payload-{i}").into_bytes())
            .with_index_key("slug", IdbKey::string(format!("slug-{i:06}")))
            .with_index_keys(
                "tags",
                vec![
                    IdbKey::string(format!("cat-{}", i % 20)),
                    IdbKey::string(format!("grp-{}", (i + 1) % 50)),
                ],
            )
    };
    bench("7_idb_tx_200_small_writes_on_2k", 1, 7, || {
        let mut eng = scan_engine.clone();
        let db = eng.get_db_mut("scan_db").unwrap();
        let mut acc = 0usize;
        for step in 0..200i64 {
            let k1 = IdbKey::int(step * 7 % 2000);
            let k2 = IdbKey::int((step * 7 + 1) % 2000);
            let mut tx = db
                .transaction(&["items"], TransactionMode::ReadWrite)
                .unwrap();
            tx.put("items", Some(k1.clone()), small_update_rec(step * 7 % 2000))
                .unwrap();
            tx.put(
                "items",
                Some(k2.clone()),
                small_update_rec((step * 7 + 1) % 2000),
            )
            .unwrap();
            if let Some(rec) = tx.get("items", &k1).unwrap() {
                acc += rec.payload.len();
            }
            tx.commit().unwrap();
        }
        black_box(acc);
    });

    // 8. 100 multi-store ReadWrite transactions with explicit abort() rollback (3 stores x 1,000 records)
    let mut multi_engine = IdbEngine::new();
    {
        let db = multi_engine.open_db("multi", 1).unwrap();
        let mut tx = db.transaction(&[], TransactionMode::VersionChange).unwrap();
        for s in ["s0", "s1", "s2"] {
            tx.create_object_store(s, ObjectStoreOptions::new()).unwrap();
            tx.create_index(s, IndexSpec::new("by_slug", "slug", true, false))
                .unwrap();
            for (k, r) in &records_2k[..1_000] {
                tx.put(s, Some(k.clone()), r.clone()).unwrap();
            }
        }
        tx.commit().unwrap();
    }
    bench("8_idb_tx_100_multistore_rollback", 1, 7, || {
        let db = multi_engine.get_db_mut("multi").unwrap();
        let mut acc = 0usize;
        for step in 0..100i64 {
            let mut tx = db
                .transaction(&["s0", "s1", "s2"], TransactionMode::ReadWrite)
                .unwrap();
            for s in ["s0", "s1", "s2"] {
                let k = IdbKey::int(step % 1000);
                tx.put(
                    s,
                    Some(k.clone()),
                    IdbRecord::from_text("rolled-back")
                        .with_index_key("slug", IdbKey::string(format!("rb-{step}"))),
                )
                .unwrap();
                tx.put(
                    s,
                    Some(IdbKey::int(50_000 + step)),
                    IdbRecord::from_text("ephemeral")
                        .with_index_key("slug", IdbKey::string(format!("eph-{step}"))),
                )
                .unwrap();
                acc += tx.get(s, &k).unwrap().map_or(0, |r| r.payload.len());
            }
            tx.abort();
        }
        black_box(acc);
    });
}
