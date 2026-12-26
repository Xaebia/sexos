// SPDX-License-Identifier: GPL-3.0-only
//! Generation-keyed process-local settings cache (`SettingsCache`) shared by
//! `appearance()` and `get(id::LANGUAGE)` so cross-process changes to `generation`
//! invalidate both cached values immediately.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SettingsCache {
    generation: u64,
    appearance_valid: bool,
    theme: i32,
    accent: i32,
    language_valid: bool,
    language: i32,
}

impl SettingsCache {
    pub const fn new() -> Self {
        Self {
            generation: 0,
            appearance_valid: false,
            theme: 0,
            accent: 0,
            language_valid: false,
            language: 0,
        }
    }

    pub fn sync_generation(&mut self, gen: u64) {
        if self.generation != gen {
            self.generation = gen;
            self.appearance_valid = false;
            self.language_valid = false;
        }
    }

    pub fn invalidate(&mut self) {
        self.appearance_valid = false;
        self.language_valid = false;
    }

    pub fn get_appearance(&mut self, gen: u64) -> Option<(i32, i32)> {
        self.sync_generation(gen);
        self.appearance_valid.then_some((self.theme, self.accent))
    }

    pub fn set_appearance(&mut self, gen: u64, theme: i32, accent: i32) {
        self.sync_generation(gen);
        self.appearance_valid = true;
        self.theme = theme;
        self.accent = accent;
    }

    pub fn get_language(&mut self, gen: u64) -> Option<i32> {
        self.sync_generation(gen);
        self.language_valid.then_some(self.language)
    }

    pub fn set_language(&mut self, gen: u64, lang: i32) {
        self.sync_generation(gen);
        self.language_valid = true;
        self.language = lang;
    }
}

#[cfg(test)]
mod tests {
    use super::SettingsCache;

    #[test]
    fn cross_process_generation_bump_invalidates_language_and_appearance() {
        let mut cache = SettingsCache::new();
        assert_eq!(cache.get_language(1), None);
        assert_eq!(cache.get_appearance(1), None);

        cache.set_appearance(1, 2, 0x112233);
        cache.set_language(1, 42);
        assert_eq!(cache.get_appearance(1), Some((2, 0x112233)));
        assert_eq!(cache.get_language(1), Some(42));

        // Another process edits `appearance.language`, bumping settings generation 1 -> 2.
        assert_eq!(cache.get_language(2), None);
        // Appearance cache was also invalidated by the generation bump.
        assert_eq!(cache.get_appearance(2), None);

        // Repopulating language at gen=2 returns new language on gen=2 hits.
        cache.set_language(2, 7);
        assert_eq!(cache.get_language(2), Some(7));

        // Explicitly changing a local setting clears both entries even before gen advances.
        cache.set_appearance(2, 1, 0x445566);
        cache.invalidate();
        assert_eq!(cache.get_language(2), None);
        assert_eq!(cache.get_appearance(2), None);
    }
}
