// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The markers an offline conversion leaves at the root of the store it
//! writes, and the gate every open passes through before anything else.
//!
//! A conversion writes its destination under `CONVERTING`, and only after
//! the data, the directories and a verification have reached the disk does
//! it publish `CONVERTED`: a manifest naming what was converted and how the
//! store's authentication and quotas are provided. Those two live outside
//! the data directory, so the manifest carries the operator's declaration
//! for each, separately: `none`, or `external` with the file the server
//! must be started with.
//!
//! The gate refuses, in every mode:
//! - a store still marked `CONVERTING`, or with a `CONVERTED.tmp`: a
//!   conversion that did not conclude, whatever else is there;
//! - a `CONVERTED` that does not parse, or whose checksum does not match;
//! - a `CONVERTED` without a declaration for authentication or quotas:
//!   activation is blocked until the operator declares both.
//!
//! A store with no marker is an ordinary store.

use std::io;
use std::path::{Path, PathBuf};

pub const CONVERTING: &str = "CONVERTING";
pub const CONVERTED: &str = "CONVERTED";
pub const CONVERTED_TMP: &str = "CONVERTED.tmp";
const MAGIC: &str = "SKCV1";
/// A manifest is a handful of short lines; anything larger is not one.
/// The largest manifest written or read: one bound for both, so nothing is
/// published that the reader refuses.
pub const MANIFEST_MAX_BYTES: u64 = 64 * 1024;
const MAX_BYTES: u64 = MANIFEST_MAX_BYTES;

/// How one external setting reaches the converted store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Declared {
    /// The operator has not said yet. Activation is blocked.
    Undeclared,
    /// Deliberately none.
    None,
    /// The file the server must be started with.
    External(PathBuf),
}

/// What the operator declared for the settings the data directory does not
/// hold.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Security {
    pub auth: Declared,
    pub quotas: Declared,
}

/// The published manifest of a concluded conversion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Manifest {
    /// The `skeg` version that converted.
    pub converter: String,
    /// sha256 of the source's digest listing.
    pub source: String,
    /// sha256 of the conversion report.
    pub report: String,
    pub security: Security,
}

impl Manifest {
    /// The manifest's bytes.
    ///
    /// # Errors
    ///
    /// A field holding a line break, or a declared path that is not
    /// absolute: neither could be read back as written.
    pub fn encode(&self) -> io::Result<Vec<u8>> {
        for field in [&self.converter, &self.source, &self.report] {
            if field.is_empty() || field.contains(['\n', '\r']) {
                return Err(invalid(format!(
                    "field {field:?} cannot be written on one line"
                )));
            }
        }
        let body = format!(
            "{MAGIC}\nconverter {}\nsource {}\nreport {}\nauth {}\nquotas {}\n",
            self.converter,
            self.source,
            self.report,
            encode_declared(&self.security.auth)?,
            encode_declared(&self.security.quotas)?,
        );
        let bytes = format!("{body}crc {:08x}\n", crc32c::crc32c(body.as_bytes())).into_bytes();
        if bytes.len() as u64 > MANIFEST_MAX_BYTES {
            return Err(invalid(format!(
                "the manifest would be {} bytes, larger than the {MANIFEST_MAX_BYTES} a reader accepts",
                bytes.len()
            )));
        }
        Ok(bytes)
    }

    /// A manifest from its bytes.
    ///
    /// # Errors
    ///
    /// Anything but exactly what [`Manifest::encode`] writes.
    pub fn parse(bytes: &[u8]) -> io::Result<Self> {
        let text = std::str::from_utf8(bytes).map_err(|_| invalid("not UTF-8".into()))?;
        let (body, crc) = text
            .rsplit_once("crc ")
            .ok_or_else(|| invalid("no checksum".into()))?;
        let crc = crc
            .strip_suffix('\n')
            .filter(|c| c.len() == 8)
            .and_then(|c| u32::from_str_radix(c, 16).ok())
            .ok_or_else(|| invalid("a malformed checksum".into()))?;
        if crc32c::crc32c(body.as_bytes()) != crc || !body.ends_with('\n') {
            return Err(invalid("the checksum does not match".into()));
        }
        let mut lines = body[..body.len() - 1].split('\n');
        if lines.next() != Some(MAGIC) {
            return Err(invalid("not a conversion manifest".into()));
        }
        let mut field = |name: &str| -> io::Result<String> {
            let line = lines.next().ok_or_else(|| invalid(format!("no {name}")))?;
            line.strip_prefix(name)
                .and_then(|rest| rest.strip_prefix(' '))
                .filter(|v| !v.is_empty())
                .map(str::to_owned)
                .ok_or_else(|| invalid(format!("no {name}")))
        };
        let converter = field("converter")?;
        let source = field("source")?;
        let report = field("report")?;
        let auth = parse_declared(&field("auth")?)?;
        let quotas = parse_declared(&field("quotas")?)?;
        if lines.next().is_some() {
            return Err(invalid("lines past the last field".into()));
        }
        Ok(Self {
            converter,
            source,
            report,
            security: Security { auth, quotas },
        })
    }
}

/// The converter's own open of its destination: a conversion begun
/// (`CONVERTING` present) and not concluded (neither `CONVERTED` nor its
/// temporary). Anything else is not a destination being written.
///
/// # Errors
///
/// `CONVERTING` absent, a manifest or its temporary present, or the checks'
/// own errors.
pub(crate) fn require_converting(root: &Path) -> io::Result<()> {
    let refuse = |why: &str| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{} is not a conversion in progress: {why}", root.display()),
        )
    };
    if !present(&root.join(CONVERTING))? {
        return Err(refuse("no CONVERTING marker"));
    }
    for marker in [CONVERTED, CONVERTED_TMP] {
        if present(&root.join(marker))? {
            return Err(refuse(&format!("{marker} is present")));
        }
    }
    Ok(())
}

/// The store's conversion state, read before an open writes or reads
/// anything else: `None` for an ordinary store, the declarations of a
/// concluded conversion, or a refusal.
///
/// # Errors
///
/// A conversion that did not conclude, a manifest that does not parse, or
/// one that leaves authentication or quotas undeclared.
pub fn gate(root: &Path) -> io::Result<Option<Security>> {
    for marker in [CONVERTING, CONVERTED_TMP] {
        if present(&root.join(marker))? {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "the conversion into {} did not conclude ({marker} is present): it is not a \
                     store to open; convert again into an empty directory",
                    root.display()
                ),
            ));
        }
    }
    let path = root.join(CONVERTED);
    if !present(&path)? {
        return Ok(None);
    }
    let bytes = read_capped(&path)?;
    let manifest = Manifest::parse(&bytes).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{} is not a valid conversion manifest: {e}", path.display()),
        )
    })?;
    for (what, declared) in [
        ("authentication", &manifest.security.auth),
        ("quotas", &manifest.security.quotas),
    ] {
        if *declared == Declared::Undeclared {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "activation is blocked: the conversion into {} does not declare how {what} \
                     is provided; declare it with `skeg convert --declare-auth <none|FILE> \
                     --declare-quotas <none|FILE> --to {}`",
                    root.display(),
                    root.display()
                ),
            ));
        }
    }
    Ok(Some(manifest.security))
}

/// A file's identity on the filesystem: device and inode.
pub type FileIdentity = (u64, u64);

/// The files an authentication backend actually read its identities and its
/// quotas from, still open: their identity is taken from the descriptors
/// when it is compared, and while they are held no other file can take it.
/// A path replaced after the read does not change them. `None` for a file
/// that did not exist.
///
/// A descriptor keeps the file, not its bytes: an edit made in place after
/// the read is not what the server holds. The supported way to change
/// either file is to replace it atomically at its path and restart.
#[derive(Debug, Clone, Copy)]
pub struct LoadedFiles<'a> {
    pub auth: Option<&'a std::fs::File>,
    pub quotas: Option<&'a std::fs::File>,
}

/// Whether a server whose authentication backend read `loaded` - `None`
/// for a server without one - satisfies what the conversion declared. The
/// declared files are resolved now and compared by identity with the files
/// read: the spelling of a path proves nothing, and neither does what a
/// path names after the read.
///
/// # Errors
///
/// A declared file the server did not read, or one that does not exist.
pub fn check_backend(declared: &Security, loaded: Option<LoadedFiles<'_>>) -> io::Result<()> {
    for (what, flag, declared, given) in [
        (
            "authentication",
            "--tenant-auth",
            &declared.auth,
            loaded.and_then(|l| l.auth),
        ),
        (
            "quotas",
            "--tenant-auth (its .quotas file)",
            &declared.quotas,
            loaded.and_then(|l| l.quotas),
        ),
    ] {
        let want = match declared {
            Declared::None => continue,
            Declared::Undeclared => {
                return Err(denied(format!(
                    "{what} is undeclared: activation is blocked"
                )));
            }
            Declared::External(want) => want,
        };
        let refused = || {
            denied(format!(
                "this store was converted with {what} declared in {}: start the server with \
                 {flag} naming that file",
                want.display()
            ))
        };
        let want_id = identity(want).map_err(|_| refused())?;
        let held = given.map(held_identity).transpose()?;
        if held != Some(want_id) {
            return Err(refused());
        }
    }
    Ok(())
}

/// The identity of an open file, from its descriptor.
fn held_identity(file: &std::fs::File) -> io::Result<FileIdentity> {
    use std::os::unix::fs::MetadataExt;
    let m = file.metadata()?;
    Ok((m.dev(), m.ino()))
}

/// The identity of the file a path resolves to, however it is spelled.
fn identity(path: &Path) -> io::Result<FileIdentity> {
    use std::os::unix::fs::MetadataExt;
    let m = std::fs::metadata(path)?;
    Ok((m.dev(), m.ino()))
}

fn present(path: &Path) -> io::Result<bool> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}

fn read_capped(path: &Path) -> io::Result<Vec<u8>> {
    skeg_platform::read_bounded(path, MAX_BYTES)
}

fn encode_declared(d: &Declared) -> io::Result<String> {
    Ok(match d {
        Declared::Undeclared => "undeclared".into(),
        Declared::None => "none".into(),
        Declared::External(p) => {
            let s = p
                .to_str()
                .filter(|s| p.is_absolute() && !s.contains(['\n', '\r']))
                .ok_or_else(|| {
                    invalid(format!("{} is not an absolute one-line path", p.display()))
                })?;
            format!("external {s}")
        }
    })
}

fn parse_declared(v: &str) -> io::Result<Declared> {
    match v {
        "undeclared" => Ok(Declared::Undeclared),
        "none" => Ok(Declared::None),
        _ => v
            .strip_prefix("external ")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .map(Declared::External)
            .ok_or_else(|| invalid(format!("an unknown declaration {v:?}"))),
    }
}

fn invalid(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

fn denied(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::PermissionDenied, msg)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest(auth: Declared, quotas: Declared) -> Manifest {
        Manifest {
            converter: "0.8.0".into(),
            source: "ab".repeat(32),
            report: "cd".repeat(32),
            security: Security { auth, quotas },
        }
    }

    #[test]
    fn a_manifest_reads_back_as_written() {
        for (auth, quotas) in [
            (Declared::Undeclared, Declared::Undeclared),
            (Declared::None, Declared::None),
            (
                Declared::External("/etc/skeg/auth kdb".into()),
                Declared::External("/etc/skeg/auth kdb.quotas".into()),
            ),
        ] {
            let m = manifest(auth, quotas);
            assert_eq!(Manifest::parse(&m.encode().unwrap()).unwrap(), m);
        }
    }

    #[test]
    fn what_cannot_be_read_back_is_not_written() {
        let relative = manifest(Declared::External("auth.kdb".into()), Declared::None);
        assert!(relative.encode().is_err(), "a relative path");
        let broken = manifest(Declared::External("/a\nb".into()), Declared::None);
        assert!(broken.encode().is_err(), "a line break in a path");
        let mut m = manifest(Declared::None, Declared::None);
        m.converter = "0.8\n".into();
        assert!(m.encode().is_err(), "a line break in a field");
    }

    #[test]
    fn only_an_intact_manifest_parses() {
        let good = manifest(Declared::None, Declared::External("/q".into()))
            .encode()
            .unwrap();
        // Every single-byte change and every truncation is refused.
        for i in 0..good.len() {
            let mut bad = good.clone();
            bad[i] ^= 0x01;
            assert!(Manifest::parse(&bad).is_err(), "byte {i} flipped");
            assert!(Manifest::parse(&good[..i]).is_err(), "truncated at {i}");
        }
        let mut longer = good.clone();
        longer.extend_from_slice(b"auth none\n");
        assert!(
            Manifest::parse(&longer).is_err(),
            "a line after the checksum"
        );
        assert!(Manifest::parse(b"").is_err());
    }

    fn root_with(files: &[(&str, &[u8])]) -> tempfile::TempDir {
        let d = tempfile::TempDir::new().unwrap();
        for (name, bytes) in files {
            std::fs::write(d.path().join(name), bytes).unwrap();
        }
        d
    }

    fn refused(root: &Path, says: &str) {
        let e = gate(root).unwrap_err();
        assert!(e.to_string().contains(says), "{e}");
    }

    #[test]
    fn the_gate_reads_every_state_of_the_markers() {
        let declared = manifest(Declared::None, Declared::None).encode().unwrap();
        let undeclared = manifest(Declared::Undeclared, Declared::None)
            .encode()
            .unwrap();
        let no_quotas = manifest(Declared::None, Declared::Undeclared)
            .encode()
            .unwrap();
        let mut corrupt = declared.clone();
        corrupt[0] ^= 0x01;

        assert_eq!(
            gate(root_with(&[]).path()).unwrap(),
            None,
            "an ordinary store"
        );
        refused(root_with(&[(CONVERTING, b"")]).path(), "did not conclude");
        refused(
            root_with(&[(CONVERTED_TMP, &declared)]).path(),
            "did not conclude",
        );
        refused(
            root_with(&[(CONVERTING, b""), (CONVERTED, &declared)]).path(),
            "did not conclude",
        );
        refused(
            root_with(&[(CONVERTED, &declared), (CONVERTED_TMP, &declared)]).path(),
            "did not conclude",
        );
        refused(root_with(&[(CONVERTED, &corrupt)]).path(), "CONVERTED");
        refused(
            root_with(&[(CONVERTED, &undeclared)]).path(),
            "activation is blocked",
        );
        refused(
            root_with(&[(CONVERTED, &no_quotas)]).path(),
            "activation is blocked",
        );
        assert_eq!(
            gate(root_with(&[(CONVERTED, &declared)]).path()).unwrap(),
            Some(Security {
                auth: Declared::None,
                quotas: Declared::None
            })
        );
    }

    #[test]
    fn a_declared_file_is_the_file_the_server_read() {
        use std::fs::File;
        let d = tempfile::TempDir::new().unwrap();
        let auth = d.path().join("auth.kdb");
        let quotas = d.path().join("auth.kdb.quotas");
        let other = d.path().join("other.kdb");
        for p in [&auth, &quotas, &other] {
            std::fs::write(p, b"x").unwrap();
        }
        let (auth_f, quotas_f, other_f) = (
            File::open(&auth).unwrap(),
            File::open(&quotas).unwrap(),
            File::open(&other).unwrap(),
        );
        let read = |a: &'static str| -> LoadedFiles<'_> {
            match a {
                "declared" => LoadedFiles {
                    auth: Some(&auth_f),
                    quotas: Some(&quotas_f),
                },
                "other auth" => LoadedFiles {
                    auth: Some(&other_f),
                    quotas: Some(&quotas_f),
                },
                "other quotas" => LoadedFiles {
                    auth: Some(&auth_f),
                    quotas: Some(&other_f),
                },
                _ => LoadedFiles {
                    auth: Some(&auth_f),
                    quotas: None,
                },
            }
        };
        let external = Security {
            auth: Declared::External(auth.clone()),
            quotas: Declared::External(quotas.clone()),
        };

        check_backend(&external, Some(read("declared"))).unwrap();
        assert!(
            check_backend(&external, None).is_err(),
            "started without auth"
        );
        assert!(
            check_backend(&external, Some(read("other auth"))).is_err(),
            "another auth file"
        );
        assert!(
            check_backend(&external, Some(read("other quotas"))).is_err(),
            "other quotas"
        );
        assert!(
            check_backend(&external, Some(read("no quotas"))).is_err(),
            "no quota file read"
        );

        // The file read, then replaced at the declared path: the held file
        // keeps its inode, so the new one cannot be mistaken for it.
        let fresh = d.path().join("fresh");
        std::fs::write(&fresh, b"y").unwrap();
        std::fs::rename(&fresh, &auth).unwrap();
        assert!(
            check_backend(&external, Some(read("declared"))).is_err(),
            "replaced after the read"
        );

        std::fs::remove_file(&quotas).unwrap();
        let now = File::open(&auth).unwrap();
        let fresh_read = LoadedFiles {
            auth: Some(&now),
            quotas: Some(&quotas_f),
        };
        assert!(
            check_backend(&external, Some(fresh_read)).is_err(),
            "a declared file that does not exist"
        );

        let none = Security {
            auth: Declared::None,
            quotas: Declared::None,
        };
        check_backend(&none, None).unwrap();
        check_backend(&none, Some(read("other auth"))).expect("more protection than declared");
    }

    /// A `CONVERTED` that is a FIFO is refused, not waited on.
    #[test]
    fn a_marker_that_is_a_fifo_is_refused_without_blocking() {
        let d = tempfile::TempDir::new().unwrap();
        let fifo = std::process::Command::new("mkfifo")
            .arg(d.path().join(CONVERTED))
            .status();
        assert!(fifo.unwrap().success());
        let root = d.path().to_path_buf();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || tx.send(gate(&root).is_err()).unwrap());
        assert_eq!(
            rx.recv_timeout(std::time::Duration::from_secs(10)),
            Ok(true),
            "blocked on the FIFO"
        );
    }
}
