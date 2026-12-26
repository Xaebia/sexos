// SPDX-License-Identifier: GPL-3.0-only
//! Weft's strings: the shared SexOS localization layer (`sex-l10n`: Fluent catalogues,
//! CLDR plurals, English fallback) with Weft's own button, menu and dialog strings
//! already added. See `sex_l10n::fluent` for the syntax.
use core::ops::{Deref, DerefMut};

pub use sex_l10n::{plural, Arg, Catalog, Problem};

/// Weft's own strings (buttons, menus, the command palette, dialogs).
pub const WEFT_EN: &str = include_str!("../i18n/en.ftl");
pub const WEFT_DE: &str = include_str!("../i18n/de.ftl");

/// Weft's own catalogues by language tag (`sh-Cyrl` is respelled automatically from `sh-Latn`).
pub const WEFT: &[(&str, &str)] = &[
    ("en", WEFT_EN),
    ("es", include_str!("../i18n/es.ftl")),
    ("pt-BR", include_str!("../i18n/pt-BR.ftl")),
    ("fr", include_str!("../i18n/fr.ftl")),
    ("de", WEFT_DE),
    ("it", include_str!("../i18n/it.ftl")),
    ("sh-Latn", include_str!("../i18n/sh-Latn.ftl")),
    ("ru", include_str!("../i18n/ru.ftl")),
    ("ka", include_str!("../i18n/ka.ftl")),
    ("el", include_str!("../i18n/el.ftl")),
    ("he", include_str!("../i18n/he.ftl")),
    ("pl", include_str!("../i18n/pl.ftl")),
    ("tr", include_str!("../i18n/tr.ftl")),
    ("ja", include_str!("../i18n/ja.ftl")),
    ("vi", include_str!("../i18n/vi.ftl")),
    ("zh-Hans-CN", include_str!("../i18n/zh-Hans-CN.ftl")),
    ("zh-Hant-TW", include_str!("../i18n/zh-Hant-TW.ftl")),
    ("ko", include_str!("../i18n/ko.ftl")),
    ("uk", include_str!("../i18n/uk.ftl")),
    ("ar", include_str!("../i18n/ar.ftl")),
];

/// The program's strings: its language's catalogue over English, with Weft's own.
#[derive(Clone, Debug)]
pub struct Strings(pub sex_l10n::Strings);

impl Default for Strings {
    fn default() -> Self { Strings::new("en") }
}

impl Strings {
    /// Strings in `language` (a BCP 47 tag such as `de` or `pt-BR`), with Weft's own.
    pub fn new(language: &str) -> Strings {
        let mut s = sex_l10n::Strings::new(language);
        s.add_set(WEFT);
        Strings(s)
    }
    /// Strings in `language` with Weft's own and the shared system catalogue (setup,
    /// languages, what every app is).
    pub fn system(language: &str) -> Strings {
        let mut s = Strings::new(language);
        s.0.add_set(sex_l10n::catalogs::SYSTEM);
        s
    }
}

impl Deref for Strings {
    type Target = sex_l10n::Strings;
    fn deref(&self) -> &sex_l10n::Strings { &self.0 }
}
impl DerefMut for Strings {
    fn deref_mut(&mut self) -> &mut sex_l10n::Strings { &mut self.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    const FTL: &str = "\
# Comment
-brand = SexOS
hello = Hello, { $name }!
welcome = Welcome to { -brand }
    on two lines.
files = { $count ->
    [0] Nothing selected
    [one] One file selected
   *[other] { $count } files selected
}
save = Save
    .tooltip = Write the file to disk
braces = Literal {\"{\"} brace
";
    #[test]
    fn messages_terms_attributes_and_plurals() {
        let mut s = Strings::new("en");
        assert!(s.add("en", FTL).is_empty());
        assert_eq!(s.format("hello", &[("name", "Andreas".into())]), "Hello, Andreas!");
        assert_eq!(s.get("welcome"), "Welcome to SexOS\non two lines.");
        assert_eq!(s.format("files", &[("count", 0usize.into())]), "Nothing selected");
        assert_eq!(s.format("files", &[("count", 1usize.into())]), "One file selected");
        assert_eq!(s.format("files", &[("count", 7usize.into())]), "7 files selected");
        assert_eq!(s.get("save.tooltip"), "Write the file to disk");
        assert_eq!(s.get("braces"), "Literal { brace");
        assert_eq!(s.get("missing-id"), "missing-id");
    }
    #[test]
    fn german_falls_back_to_english_and_weft_ships_german() {
        let mut s = Strings::new("de");
        s.add("en", "only-en = Only English\n");
        s.add("de", "hello = Hallo\n");
        assert_eq!(s.get("hello"), "Hallo");
        assert_eq!(s.get("only-en"), "Only English");
        assert_eq!(s.get("weft-ok"), "OK");
        assert_eq!(s.get("weft-cancel"), "Abbrechen");
    }
    #[test]
    fn system_strings_come_with_weft_strings() {
        let s = Strings::system("de");
        assert_eq!(s.get("weft-save"), "Speichern");
        assert_eq!(s.get("language-title"), "Sprache");
    }
    #[test]
    fn plural_rules() {
        assert_eq!(plural("en", 1.0), "one");
        assert_eq!(plural("fr", 0.0), "one");
        assert_eq!(plural("ru", 21.0), "one");
        assert_eq!(plural("ru", 3.0), "few");
        assert_eq!(plural("ru", 11.0), "many");
        assert_eq!(plural("sh", 11.0), "other");
        assert_eq!(plural("pl", 22.0), "few");
        assert_eq!(plural("pl", 25.0), "many");
        assert_eq!(plural("ar", 0.0), "zero");
        assert_eq!(plural("ar", 105.0), "few");
        assert_eq!(plural("ja", 1.0), "other");
        assert_eq!(plural("ko", 1.0), "other");
        assert_eq!(plural("tr", 1.0), "one");
    }
    #[test]
    fn every_weft_message_has_a_german_translation() {
        let mut en = Catalog::default();
        assert!(en.add_ftl(WEFT_EN).is_empty());
        let mut de = Catalog::default();
        assert!(de.add_ftl(WEFT_DE).is_empty());
        for id in en.ids() { assert!(de.has(id), "{id} lacks German"); }
    }
    #[test]
    fn every_offered_language_has_complete_weft_catalogue_and_plurals() {
        let mut en = Catalog::default();
        assert!(en.add_ftl(WEFT_EN).is_empty());
        for (tag, ftl) in WEFT {
            if *tag != "en" {
                assert_eq!(sex_l10n::catalogs::status(ftl), Some("machine-draft"), "{tag}: must declare # status: machine-draft");
            }
            let mut c = Catalog::default();
            let problems = c.add_ftl(ftl);
            assert!(problems.is_empty(), "{tag}: {problems:?}");
            for id in en.ids() {
                assert!(c.has(id), "{tag} lacks {id}");
                assert_eq!(c.variables(id), en.variables(id), "{tag} {id}: variables differ");
            }
            let cats = sex_l10n::plural::categories(tag);
            for id in ["weft-items", "weft-selected"] {
                let keys = c.variant_keys(id);
                for cat in cats.iter().filter(|k| **k != "other") {
                    assert!(keys.iter().any(|k| k == cat), "{tag} {id}: missing plural [{cat}]");
                }
            }
        }
        // Every language in sex_l10n::LANGUAGES resolves Weft strings (including sh-Cyrl & ar RTL).
        for l in sex_l10n::LANGUAGES {
            let s = Strings::system(l.tag);
            assert!(s.has_local("weft-save") || l.tag == "en", "{} missing weft-save", l.tag);
            assert_eq!(s.direction(), l.direction, "{}", l.tag);
        }
        let ar = Strings::system("ar");
        assert_eq!(ar.format("weft-items", &[("count", 0usize.into())]), "لا عناصر");
        assert_eq!(ar.format("weft-items", &[("count", 1usize.into())]), "عنصر واحد");
        assert_eq!(ar.format("weft-items", &[("count", 2usize.into())]), "عنصران");
        assert_eq!(ar.format("weft-items", &[("count", 5usize.into())]), "5 عناصر");
        assert_eq!(ar.format("weft-items", &[("count", 15usize.into())]), "15 عنصرًا");
        assert_eq!(ar.format("weft-items", &[("count", 100usize.into())]), "100 عنصر");
        assert_eq!(Strings::system("sh-Cyrl").get("weft-save"), "Сачувај");
    }
}
