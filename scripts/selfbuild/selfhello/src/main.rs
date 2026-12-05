// SPDX-License-Identifier: GPL-3.0-only
//! Built on SexOS by native cargo, rustc and wild, then run there
//! (scripts/selfbuild/cargo_program_gate.py reads the line it prints).

use sex_std as _;

use std::collections::BTreeMap;

fn main() {
    // A little of std that needs the allocator, formatting, threads and the heap.
    let words = ["built", "on", "sexos", "by", "sexos"];
    let counted = std::thread::spawn(move || {
        let mut counts = BTreeMap::new();
        for word in words {
            *counts.entry(word).or_insert(0u32) += 1;
        }
        counts
    })
    .join()
    .unwrap();
    let text: Vec<String> = counted.iter().map(|(word, count)| format!("{word}={count}")).collect();
    println!("selfhello: {} args={}", text.join(" "), std::env::args().count());
}
