// SPDX-License-Identifier: GPL-3.0-only
//! The Pinyin dictionary (data/pinyin.txt, built by scripts/gen_pinyin_table.py),
//! indexed at compile time by an O(1) single-syllable hash table plus narrow
//! per-first-syllable byte ranges in the sorted text (no runtime allocation).
static TEXT: &str = include_str!("../data/pinyin.txt");

const TABLE_SIZE: usize = 1024;
const TABLE_MASK: usize = TABLE_SIZE - 1;
const MAX_SYLLABLE_LEN: usize = 6;
const MAX_KEY_LEN: usize = MAX_SYLLABLE_LEN * 2 + 1;

const SINGLE_SYLLABLES: [&str; 405] = [
    "a", "ai", "an", "ang", "ao", "ba", "bai", "ban", "bang", "bao", "bei", "ben", "beng", "bi", "bian", "biao",
    "bie", "bin", "bing", "bo", "bu", "ca", "cai", "can", "cang", "cao", "ce", "cen", "ceng", "cha", "chai", "chan",
    "chang", "chao", "che", "chen", "cheng", "chi", "chong", "chou", "chu", "chuai", "chuan", "chuang", "chui", "chun", "chuo", "ci",
    "cong", "cou", "cu", "cuan", "cui", "cun", "cuo", "da", "dai", "dan", "dang", "dao", "de", "dei", "deng", "di",
    "dia", "dian", "diao", "die", "ding", "diu", "dong", "dou", "du", "duan", "dui", "dun", "duo", "e", "ei", "en",
    "er", "fa", "fan", "fang", "fei", "fen", "feng", "fo", "fou", "fu", "ga", "gai", "gan", "gang", "gao", "ge",
    "gei", "gen", "geng", "gong", "gou", "gu", "gua", "guai", "guan", "guang", "gui", "gun", "guo", "ha", "hai", "han",
    "hang", "hao", "he", "hei", "hen", "heng", "hong", "hou", "hu", "hua", "huai", "huan", "huang", "hui", "hun", "huo",
    "ji", "jia", "jian", "jiang", "jiao", "jie", "jin", "jing", "jiong", "jiu", "ju", "juan", "jue", "jun", "ka", "kai",
    "kan", "kang", "kao", "ke", "ken", "keng", "kong", "kou", "ku", "kua", "kuai", "kuan", "kuang", "kui", "kun", "kuo",
    "la", "lai", "lan", "lang", "lao", "le", "lei", "leng", "li", "lia", "lian", "liang", "liao", "lie", "lin", "ling",
    "liu", "lo", "long", "lou", "lu", "luan", "lun", "luo", "lv", "lve", "ma", "mai", "man", "mang", "mao", "me",
    "mei", "men", "meng", "mi", "mian", "miao", "mie", "min", "ming", "miu", "mo", "mou", "mu", "na", "nai", "nan",
    "nang", "nao", "ne", "nei", "nen", "neng", "ng", "ni", "nian", "niang", "niao", "nie", "nin", "ning", "niu", "nong",
    "nou", "nu", "nuan", "nuo", "nv", "nve", "o", "ou", "pa", "pai", "pan", "pang", "pao", "pei", "pen", "peng",
    "pi", "pian", "piao", "pie", "pin", "ping", "po", "pou", "pu", "qi", "qia", "qian", "qiang", "qiao", "qie", "qin",
    "qing", "qiong", "qiu", "qu", "quan", "que", "qun", "ran", "rang", "rao", "re", "ren", "reng", "ri", "rong", "rou",
    "ru", "ruan", "rui", "run", "ruo", "sa", "sai", "san", "sang", "sao", "se", "sen", "seng", "sha", "shai", "shan",
    "shang", "shao", "she", "shei", "shen", "sheng", "shi", "shou", "shu", "shua", "shuai", "shuan", "shuang", "shui", "shun", "shuo",
    "si", "song", "sou", "su", "suan", "sui", "sun", "suo", "ta", "tai", "tan", "tang", "tao", "te", "teng", "ti",
    "tian", "tiao", "tie", "ting", "tong", "tou", "tu", "tuan", "tui", "tun", "tuo", "wa", "wai", "wan", "wang", "wei",
    "wen", "weng", "wo", "wu", "xi", "xia", "xian", "xiang", "xiao", "xie", "xin", "xing", "xiong", "xiu", "xu", "xuan",
    "xue", "xun", "ya", "yan", "yang", "yao", "ye", "yi", "yin", "ying", "yo", "yong", "you", "yu", "yuan", "yue",
    "yun", "za", "zai", "zan", "zang", "zao", "ze", "zei", "zen", "zeng", "zha", "zhai", "zhan", "zhang", "zhao", "zhe",
    "zhen", "zheng", "zhi", "zhong", "zhou", "zhu", "zhua", "zhuai", "zhuan", "zhuang", "zhui", "zhun", "zhuo", "zi", "zong", "zou",
    "zu", "zuan", "zui", "zun", "zuo",
];

#[derive(Clone, Copy)]
struct SyllableSlot {
    /// Packed 1..=6 lowercase ASCII bytes (0 = empty slot).
    key: u64,
    /// Byte offset in `TEXT` of the single-syllable words slice.
    words_off: u32,
    /// Byte length in `TEXT` of the single-syllable words slice.
    words_len: u16,
    /// Byte length of the contiguous `syl-*` block immediately following `words_off + words_len + 1`.
    group_len: u16,
}

#[inline]
const fn pack_syllable(bytes: &[u8]) -> u64 {
    let len = bytes.len();
    if len == 0 || len > MAX_SYLLABLE_LEN {
        return 0;
    }
    let mut acc = 0u64;
    let mut i = 0;
    while i < len {
        let b = bytes[i];
        if b.wrapping_sub(b'a') >= 26 {
            return 0;
        }
        acc = (acc << 8) | (b as u64);
        i += 1;
    }
    acc
}

#[inline]
const fn hash_key(key: u64) -> usize {
    (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 54) as usize & TABLE_MASK
}

const fn line_start_const(text: &[u8], lo: usize, mid: usize) -> usize {
    let mut i = mid;
    while i > lo {
        i -= 1;
        if text[i] == b'\n' {
            return i + 1;
        }
    }
    lo
}

const fn line_end_const(text: &[u8], start: usize, hi: usize) -> usize {
    let mut i = start;
    while i < hi && text[i] != b'\n' {
        i += 1;
    }
    i
}

const fn key_cmp_const(text: &[u8], start: usize, end: usize, target: &[u8]) -> i8 {
    let mut i = 0;
    let mut pos = start;
    while pos < end && text[pos] != b' ' {
        if i == target.len() {
            return 1;
        }
        if text[pos] != target[i] {
            return if text[pos] < target[i] { -1 } else { 1 };
        }
        pos += 1;
        i += 1;
    }
    if i < target.len() { -1 } else { 0 }
}

const fn starts_with_dash_const(text: &[u8], start: usize, end: usize, prefix: &[u8]) -> bool {
    if end - start <= prefix.len() {
        return false;
    }
    let mut i = 0;
    while i < prefix.len() {
        if text[start + i] != prefix[i] {
            return false;
        }
        i += 1;
    }
    text[start + prefix.len()] == b'-'
}

const fn find_group_end_const(text: &[u8], group_lo: usize, syl: &[u8]) -> usize {
    if group_lo >= text.len() {
        return text.len();
    }
    let first_end = line_end_const(text, group_lo, text.len());
    if !starts_with_dash_const(text, group_lo, first_end, syl) {
        return group_lo;
    }
    // Exponential bound search from group_lo (max group is ~6.3 KiB), then binary search.
    let mut step = 512usize;
    let mut hi = group_lo + step;
    while hi < text.len() {
        let s = line_start_const(text, group_lo, hi);
        let e = line_end_const(text, s, text.len());
        if !starts_with_dash_const(text, s, e, syl) {
            hi = s;
            break;
        }
        step *= 2;
        hi = group_lo + step;
    }
    if hi > text.len() {
        hi = text.len();
    }
    let mut lo = group_lo;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let start = line_start_const(text, lo, mid);
        let end = line_end_const(text, start, text.len());
        if starts_with_dash_const(text, start, end, syl) {
            lo = if end < text.len() { end + 1 } else { text.len() };
        } else {
            hi = start;
        }
    }
    lo
}

const fn build_table() -> [SyllableSlot; TABLE_SIZE] {
    const EMPTY: SyllableSlot = SyllableSlot { key: 0, words_off: 0, words_len: 0, group_len: 0 };
    let mut table = [EMPTY; TABLE_SIZE];
    let text = TEXT.as_bytes();
    let mut pos = 0usize;
    let mut i = 0;
    while i < SINGLE_SYLLABLES.len() {
        let syl = SINGLE_SYLLABLES[i].as_bytes();
        let key = pack_syllable(syl);
        assert!(key != 0, "invalid single syllable");
        let line_start = pos;
        let line_end = line_end_const(text, line_start, text.len());
        assert!(key_cmp_const(text, line_start, line_end, syl) == 0, "SINGLE_SYLLABLES out of sync with data/pinyin.txt");
        let words_off = line_start + syl.len() + 1;
        assert!(words_off <= line_end && text[line_start + syl.len()] == b' ');
        let words_len = line_end - words_off;
        assert!(words_len <= u16::MAX as usize);
        let group_lo = if line_end < text.len() { line_end + 1 } else { text.len() };
        let group_hi = find_group_end_const(text, group_lo, syl);
        let group_len = group_hi - group_lo;
        assert!(group_len <= u16::MAX as usize);
        pos = group_hi;

        let mut slot = hash_key(key);
        while table[slot].key != 0 {
            assert!(table[slot].key != key, "duplicate single syllable");
            slot = (slot + 1) & TABLE_MASK;
        }
        table[slot] = SyllableSlot {
            key,
            words_off: words_off as u32,
            words_len: words_len as u16,
            group_len: group_len as u16,
        };
        i += 1;
    }
    assert!(pos == text.len(), "data/pinyin.txt contains uncovered trailing entries");
    table
}

static SYLLABLE_TABLE: [SyllableSlot; TABLE_SIZE] = build_table();

#[inline]
fn find_slot(bytes: &[u8]) -> Option<SyllableSlot> {
    let key = pack_syllable(bytes);
    if key == 0 {
        return None;
    }
    let mut idx = hash_key(key);
    loop {
        let slot = SYLLABLE_TABLE[idx];
        if slot.key == key {
            return Some(slot);
        }
        if slot.key == 0 {
            return None;
        }
        idx = (idx + 1) & TABLE_MASK;
    }
}

/// O(1) check whether `bytes` is a single Mandarin Pinyin syllable in `pinyin.txt`.
#[inline]
pub(crate) fn is_syllable_bytes(bytes: &[u8]) -> bool {
    find_slot(bytes).is_some()
}

/// O(1) lookup for a single Mandarin Pinyin syllable.
#[inline]
pub(crate) fn lookup_single_bytes(bytes: &[u8]) -> Option<&'static str> {
    let slot = find_slot(bytes)?;
    let start = slot.words_off as usize;
    let end = start + slot.words_len as usize;
    Some(&TEXT[start..end])
}

/// Fast two-syllable lookup (`s1-s2`) using the compile-time `s1` byte range.
#[inline]
pub(crate) fn lookup_pair_bytes(s1: &[u8], s2: &[u8]) -> Option<&'static str> {
    let slot = find_slot(s1)?;
    if slot.group_len == 0 || !is_syllable_bytes(s2) {
        return None;
    }
    let text = TEXT.as_bytes();
    let group_lo = slot.words_off as usize + slot.words_len as usize + 1;
    let group_hi = group_lo + slot.group_len as usize;
    let prefix_len = s1.len() + 1; // "s1-"
    let (mut lo, mut hi) = (group_lo, group_hi);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let mut start = mid;
        while start > lo {
            start -= 1;
            if text[start] == b'\n' {
                start += 1;
                break;
            }
        }
        let k2_start = start + prefix_len;
        let mut sp = k2_start;
        while sp < hi && text[sp] != b' ' {
            sp += 1;
        }
        match text[k2_start..sp].cmp(s2) {
            core::cmp::Ordering::Equal => {
                let mut end = sp + 1;
                while end < hi && text[end] != b'\n' {
                    end += 1;
                }
                return Some(&TEXT[sp + 1..end]);
            }
            core::cmp::Ordering::Less => {
                let mut end = sp + 1;
                while end < hi && text[end] != b'\n' {
                    end += 1;
                }
                lo = if end < hi { end + 1 } else { hi };
            }
            core::cmp::Ordering::Greater => {
                hi = start;
            }
        }
    }
    None
}

/// The space-separated words for `key` (syllables joined by `-`), most common first.
#[inline]
pub fn lookup(key: &str) -> Option<&'static str> {
    let kb = key.as_bytes();
    if kb.is_empty() || kb.len() > MAX_KEY_LEN {
        return None;
    }
    let mut dash = None;
    let mut i = 0;
    while i < kb.len() {
        if kb[i] == b'-' {
            dash = Some(i);
            break;
        }
        i += 1;
    }
    match dash {
        None => lookup_single_bytes(kb),
        Some(pos) => lookup_pair_bytes(&kb[..pos], &kb[pos + 1..]),
    }
}
