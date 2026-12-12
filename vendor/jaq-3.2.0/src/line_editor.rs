// SexOS: the part of rustyline's API that jaq's REPL uses, over plain standard input.
// Spindle's window edits the line and sends it on Enter; history is kept in memory and
// appended to the history file like rustyline's `append_history`.
pub mod error {
    #[derive(Debug)]
    pub enum ReadlineError {
        Io(std::io::Error),
        Eof,
        Interrupted,
    }
    impl core::fmt::Display for ReadlineError {
        fn fmt(&self, f: &mut core::fmt::Formatter) -> core::fmt::Result {
            match self {
                Self::Io(e) => e.fmt(f),
                Self::Eof => f.write_str("EOF"),
                Self::Interrupted => f.write_str("Interrupted"),
            }
        }
    }
    impl std::error::Error for ReadlineError {}
    impl From<std::io::Error> for ReadlineError {
        fn from(e: std::io::Error) -> Self { Self::Io(e) }
    }
}

pub mod config {
    pub enum Behavior { PreferTerm }
    #[derive(Default)]
    pub struct Config;
    pub struct Builder;
    impl Config {
        pub fn builder() -> Builder { Builder }
    }
    impl Builder {
        pub fn behavior(self, _: Behavior) -> Self { self }
        pub fn auto_add_history(self, _: bool) -> Self { self }
        pub fn build(self) -> Config { Config }
    }
}

use error::ReadlineError;
use std::io::{BufRead, Write};

pub struct DefaultEditor { lines: Vec<String> }

impl DefaultEditor {
    pub fn with_config(_: config::Config) -> Result<Self, ReadlineError> { Ok(Self { lines: Vec::new() }) }
    pub fn load_history(&mut self, _: &std::path::Path) -> Result<(), ReadlineError> { Ok(()) }
    pub fn append_history(&mut self, path: &std::path::Path) -> Result<(), ReadlineError> {
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
        for l in &self.lines { writeln!(f, "{l}")?; }
        Ok(())
    }
    pub fn readline(&mut self, prompt: &str) -> Result<String, ReadlineError> {
        let mut out = std::io::stdout();
        out.write_all(prompt.as_bytes())?;
        out.flush()?;
        let mut line = String::new();
        if std::io::stdin().lock().read_line(&mut line)? == 0 { return Err(ReadlineError::Eof); }
        while line.ends_with('\n') || line.ends_with('\r') { line.pop(); }
        self.lines.push(line.clone());
        Ok(line)
    }
}
