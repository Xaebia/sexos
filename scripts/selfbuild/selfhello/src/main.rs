// SPDX-License-Identifier: GPL-3.0-only
//! Built on SexOS by native cargo, rustc and wild, then run there
//! (scripts/selfbuild/cargo_program_gate.py reads the line it prints).

use std::collections::BTreeMap;

use generic_array::{typenum::U4, GenericArray};

#[rustversion::since(1.60)]
fn expanded() -> &'static str {
    "macro"
}

#[const_fn::const_fn("1.46")]
pub const fn twice(value: u32) -> u32 {
    value * 2
}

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
    let array: GenericArray<u8, U4> = GenericArray::default();
    let line = b"built on sexos";
    let packed = miniz_oxide::deflate::compress_to_vec(line, 6);
    let roundtrip = miniz_oxide::inflate::decompress_to_vec(&packed).is_ok_and(|back| back == line);
    println!(
        "selfhello: {} args={} macros={}{} array={} find={:?} roundtrip={}",
        text.join(" "),
        std::env::args().count(),
        expanded(),
        twice(21),
        array.len(),
        memchr::memchr(b'o', line),
        roundtrip
    );
}
