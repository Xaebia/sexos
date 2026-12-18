// SexOS: std's Hermit target (SexOS's x86_64-sex-std.json) has std::fs but no
// std::os::unix, so tempfile's unix.rs does not build there and other.rs refuses every
// call. These do the same jobs with plain std::fs. A file is never shared with another
// program while it is temporary, so persist without overwrite checks the target first
// (no link(2) on SexOS); the window between the check and the rename is accepted.
use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::Path;

pub fn create_named(
    path: &Path,
    open_options: &mut OpenOptions,
    _permissions: Option<&std::fs::Permissions>,
) -> io::Result<File> {
    open_options.read(true).write(true).create_new(true).open(path)
}

pub fn create(dir: &Path) -> io::Result<File> {
    // An unnamed file: a named one, removed at once where the file service allows that
    // while it is open (otherwise it stays as a `.tmp` file).
    for _ in 0..64 {
        let path = dir.join(format!(".tmp{:016x}", fastrand::u64(..)));
        match OpenOptions::new().read(true).write(true).create_new(true).open(&path) {
            Ok(f) => {
                let _ = fs::remove_file(&path);
                return Ok(f);
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(io::Error::new(io::ErrorKind::AlreadyExists, "too many temporary files exist"))
}

pub fn reopen(_file: &File, path: &Path) -> io::Result<File> {
    OpenOptions::new().read(true).write(true).open(path)
}

pub fn persist(old_path: &Path, new_path: &Path, overwrite: bool) -> io::Result<()> {
    if !overwrite && fs::symlink_metadata(new_path).is_ok() {
        return Err(io::Error::new(io::ErrorKind::AlreadyExists, "the target file exists"));
    }
    fs::rename(old_path, new_path)
}

pub fn keep(_: &Path) -> io::Result<()> {
    Ok(())
}
