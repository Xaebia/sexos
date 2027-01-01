// SPDX-License-Identifier: GPL-3.0-only
//! Bitmap-accelerated POSIX file descriptor table: O(1) lowest-free-FD
//! allocation, O(1) `F_DUPFD` (`insert_at_least`), O(1) close, and a hard
//! `MAX_FDS` cap preventing unbounded table growth from untrusted `arg` values.

/// Upper bound on open descriptor numbers per program (matching typical
/// `RLIMIT_NOFILE` ceilings while preventing OOM on huge `F_DUPFD` targets).
pub const MAX_FDS: usize = 65_536;

/// Why [`FdTable::insert_at_least`] refused to allocate a descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InsertAtError {
    /// `min_fd < 0` or `min_fd >= MAX_FDS` (`EINVAL`).
    Invalid,
    /// Every descriptor slot in `min_fd..MAX_FDS` is occupied (`EMFILE`).
    TooMany,
}

/// Descriptor table preserving POSIX lowest-free-FD semantics with a 64-bit
/// free-slot bitmap (`bit = 1` means the slot is free within `0..slots.len()`).
pub struct FdTable<T> {
    slots: Vec<Option<T>>,
    free_bits: Vec<u64>,
    min_free_word: usize,
}

impl<T> Default for FdTable<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> FdTable<T> {
    #[inline]
    pub const fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_bits: Vec::new(),
            min_free_word: 0,
        }
    }

    #[inline]
    pub fn is_uninitialized(&self) -> bool {
        self.slots.is_empty()
    }

    /// Seeds descriptors 0, 1, 2 (stdin, stdout, stderr) on first use.
    pub fn init_stdio(&mut self, stdin: T, stdout: T, stderr: T) {
        self.slots.reserve(16);
        self.slots.push(Some(stdin));
        self.slots.push(Some(stdout));
        self.slots.push(Some(stderr));
        self.free_bits.push(0);
        self.min_free_word = 1;
    }

    #[inline]
    pub fn get(&self, fd: i32) -> Option<&T> {
        if fd < 0 {
            return None;
        }
        self.slots.get(fd as usize).and_then(Option::as_ref)
    }

    #[inline]
    pub fn get_mut(&mut self, fd: i32) -> Option<&mut T> {
        if fd < 0 {
            return None;
        }
        self.slots.get_mut(fd as usize).and_then(Option::as_mut)
    }

    /// Inserts `val` at the lowest free descriptor number (`0..MAX_FDS`), or
    /// returns `None` when the table is full (`EMFILE`).
    pub fn insert(&mut self, val: T) -> Option<i32> {
        for w in self.min_free_word..self.free_bits.len() {
            let word = self.free_bits[w];
            if word != 0 {
                let bit = word.trailing_zeros() as usize;
                let idx = w * 64 + bit;
                self.free_bits[w] &= !(1u64 << bit);
                self.min_free_word = w;
                self.slots[idx] = Some(val);
                return Some(idx as i32);
            }
        }
        let idx = self.slots.len();
        if idx >= MAX_FDS {
            return None;
        }
        self.slots.push(Some(val));
        let need_words = self.slots.len().div_ceil(64);
        if self.free_bits.len() < need_words {
            self.free_bits.push(0);
        }
        self.min_free_word = self.free_bits.len();
        Some(idx as i32)
    }

    /// Inserts `val` at the lowest free descriptor number `>= min_fd`
    /// (`fcntl(F_DUPFD / F_DUPFD_CLOEXEC)`), in O(1) without temporary dups.
    pub fn insert_at_least(&mut self, min_fd: i32, val: T) -> Result<i32, InsertAtError> {
        if min_fd < 0 || (min_fd as usize) >= MAX_FDS {
            return Err(InsertAtError::Invalid);
        }
        let min = min_fd as usize;
        let start_word = min / 64;
        let start_bit = min % 64;
        if start_word < self.free_bits.len() {
            let first = self.free_bits[start_word] & (u64::MAX << start_bit);
            if first != 0 {
                let bit = first.trailing_zeros() as usize;
                let idx = start_word * 64 + bit;
                self.free_bits[start_word] &= !(1u64 << bit);
                self.slots[idx] = Some(val);
                return Ok(idx as i32);
            }
            for w in (start_word + 1)..self.free_bits.len() {
                let word = self.free_bits[w];
                if word != 0 {
                    let bit = word.trailing_zeros() as usize;
                    let idx = w * 64 + bit;
                    self.free_bits[w] &= !(1u64 << bit);
                    self.slots[idx] = Some(val);
                    return Ok(idx as i32);
                }
            }
        }
        let idx = self.slots.len().max(min);
        if idx >= MAX_FDS {
            return Err(InsertAtError::TooMany);
        }
        let need_words = (idx + 1).div_ceil(64);
        if self.free_bits.len() < need_words {
            self.free_bits.resize(need_words, 0);
        }
        let old_len = self.slots.len();
        if idx > old_len {
            self.slots.resize_with(idx, || None);
            let first_w = old_len / 64;
            let first_b = old_len % 64;
            let last_w = (idx - 1) / 64;
            let last_b = (idx - 1) % 64;
            if first_w == last_w {
                let mask = (u64::MAX << first_b) & (u64::MAX >> (63 - last_b));
                self.free_bits[first_w] |= mask;
            } else {
                self.free_bits[first_w] |= u64::MAX << first_b;
                for w in (first_w + 1)..last_w {
                    self.free_bits[w] = u64::MAX;
                }
                self.free_bits[last_w] |= u64::MAX >> (63 - last_b);
            }
            if first_w < self.min_free_word {
                self.min_free_word = first_w;
            }
        }
        self.slots.push(Some(val));
        Ok(idx as i32)
    }

    /// Removes and returns the entry at `fd` in O(1), marking the slot free.
    pub fn remove(&mut self, fd: i32) -> Option<T> {
        if fd < 0 {
            return None;
        }
        let idx = fd as usize;
        let val = self.slots.get_mut(idx)?.take()?;
        let w = idx / 64;
        self.free_bits[w] |= 1u64 << (idx % 64);
        if w < self.min_free_word {
            self.min_free_word = w;
        }
        Some(val)
    }

    #[inline]
    pub fn slots_len(&self) -> usize {
        self.slots.len()
    }
}
