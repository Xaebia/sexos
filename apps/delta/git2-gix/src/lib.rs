//! SexOS: the slice of `git2` (libgit2, C) that delta 0.23 uses, on gitoxide's pure-Rust
//! config parser: reading git config (system, user, repository), finding the repository
//! at or above a folder, and the `origin` remote's URL. Config `include`s are not followed.
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct Error(String);
impl Error {
    pub fn message(&self) -> &str { &self.0 }
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(&self.0) }
}
impl std::error::Error for Error {}
fn err(s: impl Into<String>) -> Error { Error(s.into()) }

/// One `name = value` line; `value` is None for a bare `name` (git's implicit true).
#[derive(Debug, Clone)]
pub struct ConfigEntry { name: String, value: Option<String> }
impl ConfigEntry {
    pub fn name(&self) -> Option<&str> { Some(&self.name) }
    pub fn value(&self) -> Option<&str> { self.value.as_deref() }
    pub fn has_value(&self) -> bool { self.value.is_some() }
}

/// Every entry of the config files read, in file order (a later one wins).
#[derive(Debug, Clone, Default)]
pub struct Config { entries: Vec<ConfigEntry> }

pub struct ConfigEntries { list: std::vec::IntoIter<ConfigEntry> }
impl ConfigEntries {
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Option<Result<ConfigEntry, Error>> { self.list.next().map(Ok) }
}
impl Iterator for ConfigEntries {
    type Item = Result<ConfigEntry, Error>;
    fn next(&mut self) -> Option<Self::Item> { self.list.next().map(Ok) }
}

/// `section.sub.name`: section and name are case-insensitive, the subsection is not.
fn canonical(key: &str) -> String {
    match (key.find('.'), key.rfind('.')) {
        (Some(a), Some(b)) if a < b => format!("{}{}{}", key[..a].to_ascii_lowercase(), &key[a..b], key[b..].to_ascii_lowercase()),
        _ => key.to_ascii_lowercase(),
    }
}

fn parse_bool(v: Option<&str>) -> Option<bool> {
    match v.map(|s| s.trim().to_ascii_lowercase()) {
        None => Some(true),
        Some(s) => match s.as_str() {
            "true" | "yes" | "on" | "1" => Some(true),
            "false" | "no" | "off" | "0" | "" => Some(false),
            _ => None,
        },
    }
}

fn parse_i64(v: &str) -> Option<i64> {
    let v = v.trim();
    let (num, mul) = match v.chars().last()?.to_ascii_lowercase() {
        'k' => (&v[..v.len() - 1], 1024),
        'm' => (&v[..v.len() - 1], 1024 * 1024),
        'g' => (&v[..v.len() - 1], 1024 * 1024 * 1024),
        _ => (v, 1),
    };
    num.trim().parse::<i64>().ok()?.checked_mul(mul)
}

impl Config {
    pub fn new() -> Result<Config, Error> { Ok(Config::default()) }

    /// One config file.
    pub fn open(path: &Path) -> Result<Config, Error> {
        let mut c = Config::default();
        c.add_file(path, true)?;
        Ok(c)
    }

    /// The system's and the user's config, as git reads them outside a repository.
    pub fn open_default() -> Result<Config, Error> {
        let mut c = Config::default();
        for p in default_paths() { c.add_file(&p, false)?; }
        Ok(c)
    }

    pub fn snapshot(&mut self) -> Result<Config, Error> { Ok(self.clone()) }

    fn add_file(&mut self, path: &Path, must_exist: bool) -> Result<(), Error> {
        if !path.is_file() {
            return if must_exist { Err(err(format!("could not find config file {}", path.display()))) } else { Ok(()) };
        }
        let file = gix_config::File::from_path_no_includes(path.to_path_buf(), gix_config::Source::User)
            .map_err(|e| err(format!("{}: {e}", path.display())))?;
        for section in file.sections() {
            let header = section.header();
            let mut prefix = header.name().to_string().to_ascii_lowercase();
            if let Some(sub) = header.subsection_name() { prefix.push('.'); prefix.push_str(&sub.to_string()); }
            let body = section.body();
            let mut seen = Vec::new();
            for name in body.value_names() {
                let lname = name.to_ascii_lowercase();
                if seen.contains(&lname) { continue; }
                seen.push(lname.clone());
                let full = format!("{prefix}.{lname}");
                // Every value of a multi-valued name, in order; a bare name has none.
                let values = body.values(&name);
                if values.is_empty() {
                    self.entries.push(ConfigEntry { name: full, value: None });
                } else {
                    match body.value_implicit(&name) {
                        Some(None) if values.len() == 1 => self.entries.push(ConfigEntry { name: full, value: None }),
                        _ => for v in values { self.entries.push(ConfigEntry { name: full.clone(), value: Some(v.to_string()) }) },
                    }
                }
            }
        }
        Ok(())
    }

    fn last(&self, key: &str) -> Option<&ConfigEntry> {
        let key = canonical(key);
        self.entries.iter().rev().find(|e| e.name == key)
    }

    pub fn get_entry(&self, key: &str) -> Result<ConfigEntry, Error> {
        self.last(key).cloned().ok_or_else(|| err(format!("config value '{key}' was not found")))
    }
    pub fn get_string(&self, key: &str) -> Result<String, Error> {
        let e = self.get_entry(key)?;
        Ok(e.value.unwrap_or_default())
    }
    pub fn get_str(&self, key: &str) -> Result<&str, Error> {
        self.last(key).map(|e| e.value.as_deref().unwrap_or("")).ok_or_else(|| err(format!("config value '{key}' was not found")))
    }
    pub fn get_bool(&self, key: &str) -> Result<bool, Error> {
        let e = self.get_entry(key)?;
        parse_bool(e.value.as_deref()).ok_or_else(|| err(format!("failed to parse '{key}' as a boolean")))
    }
    pub fn get_i64(&self, key: &str) -> Result<i64, Error> {
        let e = self.get_entry(key)?;
        e.value.as_deref().and_then(parse_i64).ok_or_else(|| err(format!("failed to parse '{key}' as an integer")))
    }
    pub fn get_i32(&self, key: &str) -> Result<i32, Error> {
        self.get_i64(key)?.try_into().map_err(|_| err(format!("'{key}' is out of range")))
    }

    /// Entries whose name matches `glob` (a regular expression, as in libgit2).
    pub fn entries(&self, glob: Option<&str>) -> Result<ConfigEntries, Error> {
        let re = match glob { Some(g) => Some(regex::Regex::new(g).map_err(|e| err(e.to_string()))?), None => None };
        let list: Vec<ConfigEntry> = self.entries.iter().filter(|e| re.as_ref().map_or(true, |r| r.is_match(&e.name))).cloned().collect();
        Ok(ConfigEntries { list: list.into_iter() })
    }
}

fn home() -> Option<PathBuf> { std::env::var_os("HOME").filter(|h| !h.is_empty()).map(PathBuf::from) }

/// System, then XDG, then ~/.gitconfig: git's order, later wins.
fn default_paths() -> Vec<PathBuf> {
    let mut v = vec![PathBuf::from("/etc/gitconfig")];
    let xdg = std::env::var_os("XDG_CONFIG_HOME").filter(|x| !x.is_empty()).map(PathBuf::from).or_else(|| home().map(|h| h.join(".config")));
    if let Some(x) = xdg { v.push(x.join("git").join("config")); }
    if let Some(h) = home() { v.push(h.join(".gitconfig")); }
    v
}

pub struct Remote { url: Option<String> }
impl Remote {
    pub fn url(&self) -> Option<&str> { self.url.as_deref() }
}

/// A repository found by walking up from a folder: its git folder and config.
pub struct Repository { git_dir: PathBuf }
impl Repository {
    pub fn discover(dir: impl AsRef<Path>) -> Result<Repository, Error> {
        let start = std::fs::canonicalize(dir.as_ref()).unwrap_or_else(|_| dir.as_ref().to_path_buf());
        for d in start.ancestors() {
            let dot = d.join(".git");
            if dot.is_dir() { return Ok(Repository { git_dir: dot }); }
            if dot.is_file() {
                // A worktree or submodule: `gitdir: <path>`.
                if let Ok(s) = std::fs::read_to_string(&dot) {
                    if let Some(p) = s.trim().strip_prefix("gitdir:") {
                        let p = PathBuf::from(p.trim());
                        return Ok(Repository { git_dir: if p.is_absolute() { p } else { d.join(p) } });
                    }
                }
            }
        }
        Err(err(format!("could not find repository at '{}'", dir.as_ref().display())))
    }

    pub fn path(&self) -> &Path { &self.git_dir }

    /// The user's config and then the repository's own.
    pub fn config(&self) -> Result<Config, Error> {
        let mut c = Config::open_default()?;
        c.add_file(&self.git_dir.join("config"), false)?;
        Ok(c)
    }

    pub fn find_remote(&self, name: &str) -> Result<Remote, Error> {
        let c = self.config()?;
        match c.last(&format!("remote.{name}.url")) {
            Some(e) => Ok(Remote { url: e.value.clone() }),
            None => Err(err(format!("remote '{name}' does not exist"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reads_values() {
        let d = std::env::temp_dir().join(format!("delta-git2-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("config");
        std::fs::write(&p, "[delta]\n\tside-by-side\n\tline-numbers = true\n\tfeatures = a b\n[delta \"Dark\"]\n\tsyntax-theme = X\n[core]\n\tbigFileThreshold = 2k\n[remote \"origin\"]\n\turl = https://example.org/r.git\n").unwrap();
        let c = Config::open(&p).unwrap();
        assert!(c.get_bool("delta.side-by-side").unwrap());
        assert!(!c.get_entry("delta.side-by-side").unwrap().has_value());
        assert_eq!(c.get_string("delta.features").unwrap(), "a b");
        assert_eq!(c.get_string("Delta.Dark.Syntax-Theme").unwrap(), "X");
        assert_eq!(c.get_i64("core.bigfilethreshold").unwrap(), 2048);
        let mut names = Vec::new();
        let mut it = c.entries(Some(r"^delta\.")).unwrap();
        while let Some(e) = it.next() { names.push(e.unwrap().name().unwrap().to_string()); }
        assert_eq!(names, ["delta.side-by-side", "delta.line-numbers", "delta.features", "delta.Dark.syntax-theme"]);
        std::fs::create_dir_all(d.join("w/.git")).unwrap();
        std::fs::copy(&p, d.join("w/.git/config")).unwrap();
        std::fs::create_dir_all(d.join("w/sub")).unwrap();
        let r = Repository::discover(d.join("w/sub")).unwrap();
        assert_eq!(r.find_remote("origin").unwrap().url(), Some("https://example.org/r.git"));
        std::fs::remove_dir_all(&d).ok();
    }
}
