//! Authenticate once per request. Only the client identity and limits travel
//! with admitted work, so key rotation cannot interrupt an active stream.
use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::Deserialize;
use serde_json::value::RawValue;
use std::{
    env,
    ffi::{CString, OsString},
    fs::{self, File},
    io::{self, Read},
    net::Ipv4Addr,
    os::{
        fd::FromRawFd,
        unix::{ffi::OsStrExt, fs::MetadataExt},
    },
    path::{Path, PathBuf},
};
use subtle::{Choice, ConditionallySelectable, ConstantTimeEq};

const MAX_FILE: u64 = 64 * 1024;
const MAX_KEY: usize = 256;

#[derive(Clone, Debug, Default)]
pub(crate) struct Client {
    pub id: Option<String>,
    pub max_requests: usize,
    pub max_tokens: usize,
    pub interactive: bool,
}

#[derive(Debug, PartialEq)]
pub(crate) enum Denial {
    Unauthorized,
    Forbidden,
    Unavailable,
}

pub(crate) struct Access {
    pub bind: Ipv4Addr,
    keys: Keys,
}

enum Keys {
    Local,
    Single(String),
    Scoped(PathBuf),
}

impl Access {
    pub(crate) fn from_env() -> Result<Self> {
        Self::parse(|name| env::var_os(name))
    }

    fn parse(read: impl Fn(&str) -> Option<OsString>) -> Result<Self> {
        let bind = match read("NANO_BIND") {
            Some(value) => value
                .to_str()
                .and_then(|s| s.parse().ok())
                .context("NANO_BIND must be an IPv4 address")?,
            None => Ipv4Addr::LOCALHOST,
        };
        match (read("NANO_API_KEY_FILE"), read("NANO_CLIENT_KEYS_FILE")) {
            // The clients Compose overlay explicitly clears the single-key
            // default inherited from the Docker image.
            (Some(single), Some(path)) if single.is_empty() => Self::scoped(bind, path.into()),
            (Some(_), Some(_)) => {
                bail!("NANO_API_KEY_FILE and NANO_CLIENT_KEYS_FILE are mutually exclusive")
            }
            (None, Some(path)) => Self::scoped(bind, path.into()),
            (path, None) => {
                let key = path
                    .map(fs::read_to_string)
                    .transpose()
                    .context("cannot read NANO_API_KEY_FILE")?;
                Self::new(bind, key)
            }
        }
    }

    pub(crate) fn new(bind: Ipv4Addr, key: Option<String>) -> Result<Self> {
        let keys = match key {
            Some(key) => {
                let key = key.trim_end_matches(['\r', '\n']);
                ensure!(
                    valid_key(key),
                    "expected a single API key of 32 to 256 printable ASCII bytes without spaces"
                );
                Keys::Single(key.to_owned())
            }
            None if bind.is_loopback() || env::var_os("NANO_ALLOW_OPEN_BIND").is_some_and(|v| v == "1") => Keys::Local,
            None => bail!("set NANO_API_KEY_FILE or NANO_CLIENT_KEYS_FILE for network access"),
        };
        Ok(Self { bind, keys })
    }

    pub(crate) fn scoped(bind: Ipv4Addr, path: PathBuf) -> Result<Self> {
        load(&path)?;
        Ok(Self {
            bind,
            keys: Keys::Scoped(path),
        })
    }

    pub(crate) fn authorize(
        &self,
        route: &str,
        authorization: Option<&str>,
    ) -> Result<Client, Denial> {
        if matches!(route, "GET /health" | "GET /ready") {
            return Ok(Client::default());
        }
        match &self.keys {
            Keys::Local => Ok(Client::default()),
            Keys::Single(key) => {
                if bool::from(same_key(key, bearer(authorization)?)) {
                    Ok(Client::default())
                } else {
                    Err(Denial::Unauthorized)
                }
            }
            Keys::Scoped(path) => {
                let clients = load(path).map_err(|_| Denial::Unavailable)?;
                let token = bearer(authorization)?;
                // Scan all keys before looking up the matching client's scopes.
                let mut index = u8::MAX;
                for (i, entry) in clients.iter().enumerate() {
                    index.conditional_assign(&(i as u8), same_key(&entry.key, token));
                }
                clients
                    .get(index as usize)
                    .ok_or(Denial::Unauthorized)?
                    .authorize(route)
            }
        }
    }
}

fn valid_key(key: &str) -> bool {
    (32..=MAX_KEY).contains(&key.len()) && key.bytes().all(|b| b.is_ascii_graphic())
}

fn bearer(header: Option<&str>) -> Result<&str, Denial> {
    let (scheme, token) = header
        .and_then(|s| s.trim().split_once(' '))
        .ok_or(Denial::Unauthorized)?;
    let token = token.trim_start();
    (scheme.eq_ignore_ascii_case("Bearer") && valid_key(token))
        .then_some(token)
        .ok_or(Denial::Unauthorized)
}

fn same_key(a: &str, b: &str) -> Choice {
    // ct_eq short-circuits on different lengths. Valid keys never contain NUL.
    fn padded(key: &str) -> [u8; MAX_KEY] {
        let mut bytes = [0; MAX_KEY];
        bytes[..key.len()].copy_from_slice(key.as_bytes());
        bytes
    }
    padded(a).ct_eq(&padded(b))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct KeyFile<'a> {
    #[serde(borrow)]
    clients: Vec<&'a RawValue>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    id: String,
    key: String,
    scopes: Vec<String>,
    #[serde(default = "default_requests")]
    max_requests: usize,
    #[serde(default = "default_tokens")]
    max_tokens: usize,
    #[serde(default)]
    interactive: bool,
}

fn default_requests() -> usize {
    4
}

fn default_tokens() -> usize {
    crate::CONTEXT
}

impl Entry {
    fn has(&self, scope: &str) -> bool {
        self.scopes.iter().any(|s| s == scope)
    }

    fn authorize(&self, route: &str) -> Result<Client, Denial> {
        let allowed = match route {
            "GET /version" => true,
            "GET /metrics" => self.has("metrics"),
            _ => self.has("inference"),
        };
        if !allowed {
            return Err(Denial::Forbidden);
        }
        Ok(Client {
            id: Some(self.id.clone()),
            max_requests: self.max_requests,
            max_tokens: self.max_tokens,
            interactive: self.interactive,
        })
    }
}

fn read_keys(path: &Path) -> Result<Vec<u8>> {
    let file = open_keys(path).context("cannot open NANO_CLIENT_KEYS_FILE")?;
    let meta = file.metadata()?;
    // SAFETY: geteuid has no preconditions.
    let uid = unsafe { libc::geteuid() };
    ensure!(
        meta.is_file()
            && matches!(meta.mode() & 0o7777, 0o400 | 0o600)
            && (meta.uid() == 0 || meta.uid() == uid),
        "NANO_CLIENT_KEYS_FILE must be a regular file owned by root or the server with mode 0400 or 0600"
    );
    ensure!(
        meta.len() <= MAX_FILE,
        "NANO_CLIENT_KEYS_FILE exceeds 64 KiB"
    );
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    file.take(MAX_FILE + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 == meta.len(),
        "NANO_CLIENT_KEYS_FILE changed while reading"
    );
    Ok(bytes)
}

fn load(path: &Path) -> Result<Vec<Entry>> {
    let bytes = read_keys(path)?;
    let file: KeyFile = object(&bytes)?;
    ensure!(
        (1..=64).contains(&file.clients.len()),
        "expected 1 to 64 clients"
    );
    let mut clients: Vec<Entry> = Vec::with_capacity(file.clients.len());
    for raw in file.clients {
        let client: Entry = object(raw.get().as_bytes())?;
        ensure!(
            (1..=64).contains(&client.id.len())
                && client
                    .id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-')),
            "invalid client id"
        );
        ensure!(valid_key(&client.key), "invalid client API key");
        let scopes = usize::from(client.has("inference")) + usize::from(client.has("metrics"));
        ensure!(
            scopes > 0 && scopes == client.scopes.len(),
            "invalid or duplicate client scopes"
        );
        ensure!(
            client.max_requests > 0 && client.max_tokens > 0,
            "client limits must be positive"
        );
        for previous in &clients {
            ensure!(client.id != previous.id, "duplicate client id");
            ensure!(
                !bool::from(same_key(&client.key, &previous.key)),
                "duplicate client API key"
            );
        }
        clients.push(client);
    }
    Ok(clients)
}

fn object<'a, T: Deserialize<'a>>(bytes: &'a [u8]) -> Result<T> {
    // Serde also accepts positional arrays for structs. Require named fields,
    // and discard deserializer errors because they can quote private values.
    ensure!(
        bytes.trim_ascii_start().starts_with(b"{"),
        "expected a JSON object in NANO_CLIENT_KEYS_FILE"
    );
    serde_json::from_slice(bytes).map_err(|_| anyhow!("invalid NANO_CLIENT_KEYS_FILE JSON"))
}

// O_NOFOLLOW alone only protects the last component. Ask Linux to reject
// symlinks throughout resolution and inspect the same descriptor we read.
fn open_keys(path: &Path) -> io::Result<File> {
    let path = CString::new(path.as_os_str().as_bytes())?;
    // SAFETY: open_how contains integers and requires zeroed extension fields.
    let mut how: libc::open_how = unsafe { std::mem::zeroed() };
    how.flags =
        (libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NONBLOCK | libc::O_NOFOLLOW | libc::O_NOCTTY)
            as u64;
    how.resolve = libc::RESOLVE_NO_SYMLINKS;
    // SAFETY: path and how remain valid for the duration of the syscall.
    let fd = unsafe {
        libc::syscall(
            libc::SYS_openat2,
            libc::AT_FDCWD,
            path.as_ptr(),
            &how,
            size_of_val(&how),
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: openat2 returned a new descriptor; File takes sole ownership.
    Ok(unsafe { File::from_raw_fd(fd as _) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};
    use std::{
        io::Write,
        os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt, symlink},
        sync::atomic::{AtomicUsize, Ordering},
    };

    const KEY: &str = "0123456789abcdef0123456789abcdef";
    const OTHER: &str = "0123456789abcdef0123456789abcdeF";
    const INFER: &str = "POST /v1/chat/completions";

    fn config() -> Value {
        json!({"clients": [
            {"id": "team-A_1.x", "key": KEY, "scopes": ["inference"]},
            {"id": "monitor", "key": OTHER, "scopes": ["metrics"]}
        ]})
    }

    struct Directory(PathBuf);

    impl Directory {
        fn new() -> Result<Self> {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let path = env::temp_dir().canonicalize()?.join(format!(
                "nano-access-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::DirBuilder::new().mode(0o700).create(&path)?;
            Ok(Self(path))
        }

        fn path(&self) -> PathBuf {
            self.0.join("clients.json")
        }

        fn replace(&self, data: impl AsRef<[u8]>) -> Result<()> {
            let tmp = self.0.join("new");
            fs::File::options()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&tmp)?
                .write_all(data.as_ref())?;
            fs::rename(tmp, self.path())?;
            Ok(())
        }
    }

    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn only_loopback_can_omit_credentials() -> Result<()> {
        let access = Access::parse(|_| None)?;
        assert_eq!(access.bind, Ipv4Addr::LOCALHOST);
        assert!(access.authorize(INFER, None).unwrap().id.is_none());
        assert!(Access::new(Ipv4Addr::UNSPECIFIED, None).is_err());
        for key in [
            "a".repeat(31),
            "b".repeat(257),
            format!("{KEY} {KEY}"),
            format!("{KEY}\n{KEY}"),
        ] {
            assert!(Access::new(Ipv4Addr::LOCALHOST, Some(key)).is_err());
        }
        Ok(())
    }

    #[test]
    fn single_key_is_read_once_and_has_no_client_partition() -> Result<()> {
        let dir = Directory::new()?;
        let path = dir.0.join("key");
        let read = |name: &str| match name {
            "NANO_BIND" => Some("0.0.0.0".into()),
            "NANO_API_KEY_FILE" => Some(path.clone().into_os_string()),
            _ => None,
        };
        assert_eq!(
            Access::parse(read).err().unwrap().to_string(),
            "cannot read NANO_API_KEY_FILE"
        );
        fs::write(&path, format!("{KEY}\r\n"))?;
        let access = Access::parse(read)?;
        fs::remove_file(path)?;
        assert_eq!(access.bind, Ipv4Addr::UNSPECIFIED);
        for route in [INFER, "GET /metrics", "GET /version"] {
            let client = access
                .authorize(route, Some(&format!(" bEaReR  {KEY}\r\n")))
                .unwrap();
            assert!(client.id.is_none());
            for value in [
                None,
                Some("Bearer wrong"),
                Some(&format!("Bearer {OTHER}")),
                Some(&format!("Basic {KEY}")),
                Some(&format!("Bearer {KEY}\0")),
            ] {
                assert_eq!(
                    access.authorize(route, value).unwrap_err(),
                    Denial::Unauthorized
                );
            }
        }
        Ok(())
    }

    #[test]
    fn only_get_probes_are_public() -> Result<()> {
        let access = Access::new(Ipv4Addr::LOCALHOST, Some(KEY.into()))?;
        for route in ["GET /health", "GET /ready"] {
            assert!(access.authorize(route, None).unwrap().id.is_none());
        }
        for route in [
            "POST /ready",
            "POST /health",
            "GET /healthz",
            "GET /version",
        ] {
            assert_eq!(
                access.authorize(route, None).unwrap_err(),
                Denial::Unauthorized
            );
        }
        Ok(())
    }

    #[test]
    fn scopes_limit_routes_and_version_accepts_either() -> Result<()> {
        let dir = Directory::new()?;
        dir.replace(config().to_string())?;
        let access = Access::parse(|name| match name {
            "NANO_BIND" => Some("0.0.0.0".into()),
            "NANO_CLIENT_KEYS_FILE" => Some(dir.path().into_os_string()),
            "NANO_API_KEY_FILE" => Some(OsString::new()),
            _ => None,
        })?;
        let infer = format!("Bearer {KEY}");
        let metrics = format!("Bearer {OTHER}");
        let client = access.authorize(INFER, Some(&infer)).unwrap();
        assert_eq!(client.id.as_deref(), Some("team-A_1.x"));
        assert_eq!(client.max_requests, 4);
        assert_eq!(client.max_tokens, crate::CONTEXT);
        assert!(!client.interactive);
        assert!(!format!("{client:?}").contains(KEY));
        let monitor = access.authorize("GET /metrics", Some(&metrics)).unwrap();
        assert_eq!(monitor.id.as_deref(), Some("monitor"));
        for token in [&infer, &metrics] {
            assert!(access.authorize("GET /version", Some(token)).is_ok());
        }
        for route in [
            INFER,
            "GET /v1/models",
            "POST /tokenize",
            "POST /version",
            "GET /other",
        ] {
            assert_eq!(
                access.authorize(route, Some(&metrics)).unwrap_err(),
                Denial::Forbidden
            );
        }
        assert_eq!(
            access.authorize("GET /metrics", Some(&infer)).unwrap_err(),
            Denial::Forbidden
        );
        for auth in [None, Some("Bearer wrong"), Some(&format!("Bearer {KEY}x"))] {
            assert_eq!(
                access.authorize(INFER, auth).unwrap_err(),
                Denial::Unauthorized
            );
        }
        Ok(())
    }

    #[test]
    fn rotation_changes_new_requests_and_preserves_client_identity() -> Result<()> {
        let dir = Directory::new()?;
        dir.replace(config().to_string())?;
        let access = Access::scoped(Ipv4Addr::UNSPECIFIED, dir.path())?;
        let old = format!("Bearer {KEY}");
        let active = access.authorize(INFER, Some(&old)).unwrap();
        let next = KEY.repeat(8);
        dir.replace(
            json!({"clients": [{
                "id": "team-A_1.x", "key": next, "scopes": ["metrics", "inference"],
                "max_requests": 2, "max_tokens": 524288, "interactive": true
            }]})
            .to_string(),
        )?;
        for revoked in [old, format!("Bearer {OTHER}")] {
            assert_eq!(
                access
                    .authorize("GET /version", Some(&revoked))
                    .unwrap_err(),
                Denial::Unauthorized
            );
        }
        for route in [INFER, "GET /metrics"] {
            let client = access
                .authorize(route, Some(&format!("Bearer {next}")))
                .unwrap();
            assert_eq!(client.id, active.id);
            assert_eq!(client.max_requests, 2);
            assert_eq!(client.max_tokens, 524288);
            assert!(client.interactive);
        }
        assert_eq!(active.max_requests, 4);
        assert!(!active.interactive);
        Ok(())
    }

    #[test]
    fn key_sources_are_mutually_exclusive() -> Result<()> {
        let dir = Directory::new()?;
        dir.replace(config().to_string())?;
        let key = dir.0.join("key");
        fs::write(&key, KEY)?;
        let err = Access::parse(|name| match name {
            "NANO_API_KEY_FILE" => Some(key.clone().into_os_string()),
            "NANO_CLIENT_KEYS_FILE" => Some(dir.path().into_os_string()),
            _ => None,
        })
        .err()
        .unwrap();
        assert!(err.to_string().contains("mutually exclusive"));
        Ok(())
    }

    #[test]
    fn invalid_or_missing_replacements_fail_closed_until_repaired() -> Result<()> {
        let dir = Directory::new()?;
        let open = || Access::scoped(Ipv4Addr::LOCALHOST, dir.path());
        assert!(open().is_err());
        dir.replace(config().to_string())?;
        let access = open()?;
        let auth = format!("Bearer {KEY}");
        let check = || access.authorize(INFER, Some(&auth));
        assert!(check().is_ok());
        dir.replace("{")?;
        assert_eq!(check().unwrap_err(), Denial::Unavailable);
        fs::remove_file(dir.path())?;
        assert_eq!(check().unwrap_err(), Denial::Unavailable);
        for route in ["GET /health", "GET /ready"] {
            assert!(access.authorize(route, None).is_ok());
        }
        dir.replace(config().to_string())?;
        assert!(check().is_ok());
        Ok(())
    }

    #[test]
    fn invalid_or_duplicate_entries_reject_the_entire_file_without_echoing_secrets() -> Result<()> {
        let dir = Directory::new()?;
        dir.replace(config().to_string())?;
        let access = Access::scoped(Ipv4Addr::LOCALHOST, dir.path())?;
        let invalid = |data: Value| -> Result<()> {
            dir.replace(data.to_string())?;
            let err = Access::scoped(Ipv4Addr::LOCALHOST, dir.path())
                .err()
                .unwrap();
            assert!(!format!("{err:?}").contains(KEY));
            let denial = access
                .authorize(INFER, Some(&format!("Bearer {KEY}")))
                .unwrap_err();
            assert_eq!(denial, Denial::Unavailable);
            Ok(())
        };
        invalid(json!({"clients": []}))?;
        invalid(json!({"clients": [{"id": "test", "key": KEY}]}))?;
        invalid(json!({"clients": [["test", KEY, ["inference"]]]}))?;
        invalid(json!([config()["clients"]]))?;
        for (field, value) in [
            ("id", json!("")),
            ("id", json!("é")),
            ("id", json!("x/y")),
            ("id", json!("a".repeat(65))),
            ("id", json!("team-A_1.x")),
            ("key", json!(KEY)),
            ("key", json!("short")),
            ("key", json!(format!("{KEY} "))),
            ("scopes", json!([])),
            ("scopes", json!(["metrics", "metrics"])),
            ("scopes", json!(["inference", KEY])),
            ("max_requests", json!(0)),
            ("max_tokens", json!(0)),
            ("interactive", json!(KEY)),
            ("max_request", json!(1)),
        ] {
            let mut data = config();
            data["clients"][1][field] = value;
            invalid(data)?;
        }
        Ok(())
    }

    #[test]
    fn accepts_at_most_64_clients() -> Result<()> {
        let dir = Directory::new()?;
        let mut clients: Vec<_> = (0..64).map(|i| {
            json!({"id": format!("{i:064}"), "key": format!("{KEY}{i}"), "scopes": ["metrics"]})
        }).collect();
        dir.replace(json!({"clients": clients}).to_string())?;
        let access = Access::scoped(Ipv4Addr::LOCALHOST, dir.path())?;
        let auth = format!("Bearer {KEY}63");
        assert!(access.authorize("GET /metrics", Some(&auth)).is_ok());
        clients.push(config()["clients"][0].clone());
        dir.replace(json!({"clients": clients}).to_string())?;
        assert_eq!(
            access.authorize("GET /metrics", Some(&auth)).unwrap_err(),
            Denial::Unavailable
        );
        Ok(())
    }

    #[test]
    fn checks_permissions_type_and_size_on_every_open() -> Result<()> {
        let dir = Directory::new()?;
        let mut data = config().to_string().into_bytes();
        data.resize(65536, b' ');
        dir.replace(&data)?;
        let access = Access::scoped(Ipv4Addr::LOCALHOST, dir.path())?;
        let check = || access.authorize(INFER, Some(&format!("Bearer {KEY}")));
        assert!(check().is_ok());
        for mode in [0o640, 0o604, 0o700, 0o1600] {
            fs::set_permissions(dir.path(), fs::Permissions::from_mode(mode))?;
            assert_eq!(check().unwrap_err(), Denial::Unavailable);
        }
        fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o400))?;
        assert!(check().is_ok());
        let original = dir.0.join("target");
        fs::rename(dir.path(), &original)?;
        let alias = dir.0.join("alias");
        symlink(&dir.0, &alias)?;
        assert!(Access::scoped(Ipv4Addr::LOCALHOST, alias.join("target")).is_err());
        symlink(&original, dir.path())?;
        assert_eq!(check().unwrap_err(), Denial::Unavailable);
        data.push(b' ');
        dir.replace(data)?;
        assert_eq!(check().unwrap_err(), Denial::Unavailable);
        fs::remove_file(dir.path())?;
        fs::create_dir(dir.path())?;
        assert_eq!(check().unwrap_err(), Denial::Unavailable);
        Ok(())
    }

    #[test]
    fn refuses_a_fifo_without_waiting_for_a_writer() -> Result<()> {
        let dir = Directory::new()?;
        let path = CString::new(dir.path().as_os_str().as_bytes())?;
        // SAFETY: path is a NUL-terminated string valid for this call.
        assert_eq!(unsafe { libc::mkfifo(path.as_ptr(), 0o600) }, 0);
        assert!(Access::scoped(Ipv4Addr::LOCALHOST, dir.path()).is_err());
        Ok(())
    }
}
