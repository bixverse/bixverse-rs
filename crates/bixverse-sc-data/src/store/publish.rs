//! Moving a freshly built experiment over an older one, so that a load which
//! fails half way never touches the files it was about to replace.

use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use crate::errors::ScDataErrors;
use crate::store::convert::sync_parent_dirs;

/// Move the named files of `from` over their namesakes in `to`.
///
/// Every source is flushed before the first rename. The old files, and a DuckDB
/// write-ahead log next to them (`<name>.wal`, which DuckDB would replay onto
/// the new file), are all moved into `from` as `<file>.old` before a new one
/// goes in. A crash can therefore leave files missing in `to`, never old and
/// new side by side. On an error every file moves back. A reader that has an
/// old file mapped keeps reading it.
///
/// ### Params
///
/// * `from` - Directory the new files were built in, on the filesystem of `to`
/// * `to` - Directory holding the files to replace
/// * `names` - File names, renamed in this order
///
/// ### Returns
///
/// `Ok(())`, or the I/O error, with `from` and `to` as they were.
pub fn publish_files(from: &Path, to: &Path, names: &[&str]) -> Result<(), ScDataErrors> {
    for name in names {
        // Windows refuses FlushFileBuffers on a read-only handle
        fs::OpenOptions::new()
            .write(true)
            .open(from.join(name))?
            .sync_all()?;
    }
    let mut moves = Vec::with_capacity(3 * names.len());
    for name in names {
        for old in [name.to_string(), format!("{name}.wal")] {
            moves.push((to.join(&old), from.join(format!("{old}.old")), true));
        }
    }
    moves.extend(names.iter().map(|n| (from.join(n), to.join(n), false)));

    let mut done = Vec::with_capacity(moves.len());
    for (src, dst, optional) in &moves {
        match fs::rename(src, dst) {
            Ok(()) => done.push((src, dst)),
            Err(e) if *optional && e.kind() == ErrorKind::NotFound => {}
            Err(e) => {
                for (src, dst) in done.into_iter().rev() {
                    fs::rename(dst, src)?;
                }
                return Err(e.into());
            }
        }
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

    /// Targets are replaced, their WAL removed and other files left alone.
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

    /// A filesystem that cannot flush a directory is not an error. procfs
    /// refuses it, as rclone and other network mounts do.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_filesystem_without_directory_sync_is_fine() {
        sync_parent_dirs(&["/proc/version"]).unwrap();
    }

    /// A rename that fails half way puts the old files and their WAL back.
    #[test]
    fn a_failed_rename_restores_the_old_set() {
        let dir = tempfile::tempdir().unwrap();
        let (from, to) = (dir.path().join("new"), dir.path().join("old"));
        fs::create_dir(&from).unwrap();
        fs::create_dir(&to).unwrap();
        for name in ["a", "b"] {
            fs::write(from.join(name), "new").unwrap();
            fs::write(to.join(name), "old").unwrap();
        }
        fs::write(to.join("a.wal"), "log").unwrap();
        // a non-empty directory in the way of `b` fails its move aside
        fs::create_dir(from.join("b.old")).unwrap();
        fs::write(from.join("b.old").join("x"), "").unwrap();

        assert!(publish_files(&from, &to, &["a", "b"]).is_err());

        for name in ["a", "b"] {
            assert_eq!(fs::read_to_string(to.join(name)).unwrap(), "old");
            assert_eq!(fs::read_to_string(from.join(name)).unwrap(), "new");
        }
        assert_eq!(fs::read_to_string(to.join("a.wal")).unwrap(), "log");
    }

    /// A missing source file is an error and no target changes.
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
