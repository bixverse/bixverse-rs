//! Moving a freshly built experiment over an older one, so that a load which
//! fails half way never touches the files it was about to replace.

use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use crate::errors::ScDataErrors;
use crate::store::convert::sync_parent_dirs;

/// Move the named files of `from` over their namesakes in `to`.
///
/// Every source is flushed before the first rename. A rename swaps a whole
/// file, so a reader that has the old one mapped keeps reading it. The set is
/// not atomic: a crash between two renames leaves a mix. A DuckDB write-ahead
/// log next to a target (`<name>.wal`) is removed just before that rename, as
/// DuckDB would replay it onto the new file.
///
/// ### Params
///
/// * `from` - Directory the new files were built in, on the filesystem of `to`
/// * `to` - Directory holding the files to replace
/// * `names` - File names, renamed in this order
///
/// ### Returns
///
/// `Ok(())`, or the I/O error.
pub fn publish_files(from: &Path, to: &Path, names: &[&str]) -> Result<(), ScDataErrors> {
    for name in names {
        // Windows refuses FlushFileBuffers on a read-only handle
        fs::OpenOptions::new()
            .write(true)
            .open(from.join(name))?
            .sync_all()?;
    }
    for name in names {
        match fs::remove_file(to.join(format!("{name}.wal"))) {
            Err(e) if e.kind() != ErrorKind::NotFound => return Err(e.into()),
            _ => {}
        }
        fs::rename(from.join(name), to.join(name))?;
    }
    let targets: Vec<_> = names.iter().map(|n| to.join(n)).collect();
    sync_parent_dirs(&targets)
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn replaces_targets_and_drops_their_wal() {
        let dir = tempfile::tempdir().unwrap();
        let (from, to) = (dir.path().join("new"), dir.path().join("old"));
        fs::create_dir(&from).unwrap();
        fs::create_dir(&to).unwrap();
        for name in ["a", "b"] {
            fs::write(from.join(name), "new").unwrap();
            fs::write(to.join(name), "old").unwrap();
        }
        fs::write(to.join("b.wal"), "stale").unwrap();
        fs::write(to.join("keep"), "old").unwrap();

        publish_files(&from, &to, &["a", "b"]).unwrap();

        assert_eq!(fs::read_to_string(to.join("a")).unwrap(), "new");
        assert_eq!(fs::read_to_string(to.join("b")).unwrap(), "new");
        assert_eq!(fs::read_to_string(to.join("keep")).unwrap(), "old");
        assert!(!to.join("b.wal").exists());
        assert!(!from.join("a").exists());
    }

    // procfs refuses to flush a directory, as rclone and other network mounts do
    #[cfg(target_os = "linux")]
    #[test]
    fn a_filesystem_without_directory_sync_is_fine() {
        sync_parent_dirs(&["/proc/version"]).unwrap();
    }

    #[test]
    fn a_missing_source_leaves_every_target() {
        let dir = tempfile::tempdir().unwrap();
        let (from, to) = (dir.path().join("new"), dir.path().join("old"));
        fs::create_dir(&from).unwrap();
        fs::create_dir(&to).unwrap();
        fs::write(from.join("a"), "new").unwrap();
        fs::write(to.join("a"), "old").unwrap();

        assert!(publish_files(&from, &to, &["a", "b"]).is_err());
        assert_eq!(fs::read_to_string(to.join("a")).unwrap(), "old");
    }
}
