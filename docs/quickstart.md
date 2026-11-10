# Quickstart: a durable vector index with a login

This tutorial runs a skeg server that requires a login, stores a few vectors
with metadata in a durable index, searches them with filters, and shows that
everything is still there after the server restarts. You pick one client:
Python, Rust, or the `skeg-cli` command line. Each client runs the same
example program, in two steps: `write` before the restart, `check` after it.

The result: a server on `127.0.0.1:6379` with one user, `ana`, and one index,
`docs`, that survives a restart with its rows, its metadata and its
deletions.

## Prerequisites

- macOS or Linux with a POSIX shell, `openssl` and `awk`.
- A Rust toolchain, 1.88 or newer, with `cargo` (for the server and the CLI).
- For the Python client: Python 3.10 or newer.
- Port 6379 free on `127.0.0.1` (stop a local Redis first, or see
  [common errors](#common-errors)).
- Two terminals: one runs the server, the other the client.

## 1. Install the server and the CLI

`skeg-server` installs the server binary, `skeg`. `skeg-cli` installs the
`skeg-cli` command; this tutorial uses it to create the logins, and it is
also one of the three clients.

```sh
cargo install skeg-server --version 0.8.0
cargo install skeg-cli --version 0.2.0
```

The install lines on this page name the 0.8 release packages; they are
verified against the published packages after publication.

## 2. Create the logins

A server started with an auth store accepts only the logins in that store.
The store holds an administrator (`root`, in tenant `ops`) and one user
(`ana`, in tenant `acme`); each tenant sees only its own keys and indexes.

Passwords are never given on the command line: `skeg-cli` reads each from a
file only its owner can read (mode `0600`). The commands below make a working
directory, generate two random passwords into such files, and create the
store. The server must not be running while the store changes.

```sh
mkdir skeg-quickstart && cd skeg-quickstart
```

<!-- quickstart: auth -->
```sh
(umask 077; openssl rand -hex 16 > root.pw; openssl rand -hex 16 > ana.pw)
skeg-cli auth init --store auth.kdb --admin-user root --admin-tenant ops --password-file root.pw
skeg-cli auth user create --store auth.kdb --user ana --tenant acme --password-file ana.pw
```

`ls -l` now shows `root.pw` and `ana.pw` as `-rw-------`, and `auth.kdb`.

## 3. Start the server

The server keeps its data in `./data` and listens on `127.0.0.1:6379` with
the RESP3 protocol. `--tenant-auth` names the auth store, `--tenant-strict`
refuses every request on a connection until it has logged in, and
`--admin-tenant` names the tenant allowed to run the administrative
commands. Run it in the first terminal, from `skeg-quickstart`:

<!-- quickstart: server -->
```sh
skeg --data-dir ./data --addr 127.0.0.1:6379 --protocol resp3 \
  --tenant-auth ./auth.kdb --tenant-strict --admin-tenant ops
```

It prints three lines, the first one:

```text
skeg 0.8.0 listening on 127.0.0.1:6379 (resp3)
```

The second names the data directory and how many indexes it holds: `0
indexes` now. The third suggests a first command to try.

## 4. Point the client at the server

Every example reads the same three environment variables, the ones
`skeg-cli` reads: the address, the user, and the path of the user's password
file. In the second terminal, from `skeg-quickstart`:

```sh
export SKEG_CLIENT__ADDR=127.0.0.1:6379
export SKEG_CLIENT__USER=ana
export SKEG_CLIENT__PASSWORD_FILE="$PWD/ana.pw"
```

The address defaults to `127.0.0.1:6379` when it is not set. The password
file follows the CLI's rules in every client: a regular file, not readable by
group or others, one trailing newline ignored.

## 5. What the example does

The `write` step:

1. **Connects and logs in** as `ana` with the password from the file.
2. **Creates the index `docs`**: 8 dimensions, the `tq2` quantized tier, the
   `disk` backend. A disk index is durable: it survives a restart.
3. **Adds six vectors**, ids 1 to 6, each with metadata `lang` and `year`.
   Vector *i* has 1.0 at position *i* mod 8 and 0.01, 0.02, ... 0.08
   elsewhere, so the numbers stay readable:

   | id | lang | year |
   |---|---|---|
   | 1 | en | 2019 |
   | 2 | it | 2020 |
   | 3 | en | 2021 |
   | 4 | it | 2022 |
   | 5 | en | 2023 |
   | 6 | it | 2024 |

4. **Searches with a filter**: only vectors whose metadata matches are
   returned. `lang = it` finds 2, 4 and 6; `year >= 2023` finds 5 and 6.
5. **Updates and deletes**: writing id 3 again replaces its vector and its
   metadata (now `lang=it year=2030`); id 4 is deleted. `lang = it` now finds
   2, 3 and 6.
6. **Remembers the index's incarnation** in the file
   `quickstart.incarnation`. The incarnation is the server's identity for
   this index: a new index with the same name would have a different one.

The `check` step, after the restart:

1. **Finds the index without creating it**, and compares its incarnation
   with the saved one: the same value means the server adopted the index
   from disk, not a new empty one.
2. **Reads vectors back**: 1 as written, 3 with its update, 4 absent.
3. **Searches again**: the filters give the same ids, and vector 3 carries
   its updated metadata. Id 4 is in no result.

Each step prints what it saw and exits non-zero at the first difference.
Metadata travels as the vector's payload, the text `lang=it year=2030`,
whose `key=value` tokens the server indexes for filters; the Python and Rust
clients build that text from a map.

## 6. Run the write step

Choose one client.

### Python

Install the client in a virtual environment:

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install skeg==0.3.0
```

Save the example as `quickstart.py`. `skeg.connect` opens a RESP3
connection and logs in; `Collection.open` creates the index, or opens it when
it exists and matches the `IndexConfig`; `eq` and `ge` build filters.

<!-- file: examples/quickstart/quickstart.py -->
```python
"""The skeg quickstart through the Python client.

    python quickstart.py write    create the index, add, search, update, delete
    python quickstart.py check    after a restart: everything is still there

Connection settings come from the environment: SKEG_CLIENT__ADDR (host:port,
default 127.0.0.1:6379), SKEG_CLIENT__USER and SKEG_CLIENT__PASSWORD_FILE.
"""
import os
import struct
import sys
from pathlib import Path

import skeg
from skeg.collection import Collection, Written
from skeg.config import IndexConfig
from skeg.errors import ServerError
from skeg.filter import eq, ge

STATE = Path("quickstart.incarnation")
CONFIG = IndexConfig(dim=8, embedding_space="quickstart", kind="tq2", backend="disk")


def vec(i):
    """Vector i: 1.0 at position i mod 8, and 0.01, 0.02, ... elsewhere."""
    return [1.0 if j == i % 8 else 0.01 * (j + 1) for j in range(8)]


def ids(matches):
    return sorted(m.id for m in matches)


def expect(what, got, want):
    if got != want:
        sys.exit(f"{step} failed: {what}: got {got!r}, expected {want!r}")


def write(c):
    # Opens the index, creating it when it does not exist yet.
    docs = Collection.open(c, "docs", CONFIG)
    expect("persistence", docs.descriptor.persistence, "durable")
    print("created index docs: dim 8, tq2, disk, durable")

    for i in range(1, 7):
        meta = {"lang": "en" if i % 2 else "it", "year": 2018 + i}
        expect(f"add {i}", docs.add(i, vec(i), metadata=meta), Written(id=i))
    print("added vectors 1-6")

    found = docs.search(vec(2), k=10, filter=eq("lang", "it"), with_payload=True)
    expect("lang = it", ids(found), [2, 4, 6])
    print("lang = it -> [2, 4, 6]")
    expect("year >= 2023", ids(docs.search(vec(5), k=10, filter=ge("year", 2023))), [5, 6])
    print("year >= 2023 -> [5, 6]")

    # Writing an existing id replaces its vector and its metadata.
    expect("update 3", docs.add(3, vec(7), metadata={"lang": "it", "year": 2030}), Written(id=3))
    expect("delete 4", docs.delete(4), Written(existed=True, id=4))
    print("updated vector 3, deleted vector 4")
    expect("lang = it", ids(docs.search(vec(2), k=10, filter=eq("lang", "it"))), [2, 3, 6])
    print("lang = it -> [2, 3, 6]")

    STATE.write_text(docs.descriptor.incarnation)
    print(f"incarnation saved to {STATE}")


def check(c):
    # Ask for the index before opening it, so nothing can create it here.
    try:
        info = c.vindex_info("docs")
    except ServerError as e:
        sys.exit(f"check failed: index docs not found ({e})")
    saved = STATE.read_text() if STATE.exists() else None
    expect("incarnation", info.incarnation, saved)
    docs = Collection.open(c, "docs", CONFIG)
    expect("incarnation", docs.descriptor.incarnation, saved)
    print("index docs adopted: same incarnation as before the restart")

    # get() returns the stored vector as little-endian f32 bytes.
    expect("vector 1", docs.get(1), struct.pack("<8f", *vec(1)))
    expect("vector 3", docs.get(3), struct.pack("<8f", *vec(7)))
    expect("vector 4", docs.get(4), None)
    print("vector 3 holds its update, vector 4 is gone")

    found = docs.search(vec(3), k=10, filter=eq("lang", "it"), with_payload=True)
    expect("lang = it", ids(found), [2, 3, 6])
    meta = {m.id: m.metadata for m in found}
    expect("metadata of 3", meta[3], {"lang": "it", "year": 2030})
    expect("metadata of 2", meta[2], {"lang": "it", "year": 2020})
    print("lang = it -> [2, 3, 6]")
    print("vector 3 has lang=it year=2030")
    expect("lang = en", ids(docs.search(vec(1), k=10, filter=eq("lang", "en"))), [1, 5])
    print("lang = en -> [1, 5]")
    expect("4 deleted", 4 in ids(docs.search(vec(4), k=10)), False)


step = sys.argv[1] if len(sys.argv) == 2 else None
if step not in ("write", "check"):
    sys.exit("usage: python quickstart.py write|check")

host, _, port = os.environ.get("SKEG_CLIENT__ADDR", "127.0.0.1:6379").rpartition(":")
user = os.environ.get("SKEG_CLIENT__USER")
with skeg.connect(host, int(port), user=user, password_file=os.environ.get("SKEG_CLIENT__PASSWORD_FILE")) as c:
    print(f"connected to {host}:{port} as {user}")
    if step == "write":
        write(c)
    else:
        check(c)
print(f"{step} ok")
```

```sh
python quickstart.py write
```

### Rust

Make a project directory `quickstart` with these two files. The crate uses
`skeg_client::resp::Client`, the RESP3 client, on tokio.

<!-- file: examples/quickstart/rust/Cargo.toml -->
```toml
[package]
name = "quickstart"
version = "0.1.0"
edition = "2024"
publish = false

[dependencies]
skeg-client = "0.3.0"
tokio = { version = "1", features = ["full"] }

# A project of its own, also when it sits inside another workspace.
[workspace]
```

<!-- file: examples/quickstart/rust/src/main.rs -->
```rust
//! The skeg quickstart through the Rust client.
//!
//!     cargo run -- write    create the index, add, search, update, delete
//!     cargo run -- check    after a restart: everything is still there
//!
//! Connection settings come from the environment: SKEG_CLIENT__ADDR
//! (host:port, default 127.0.0.1:6379), SKEG_CLIENT__USER and
//! SKEG_CLIENT__PASSWORD_FILE.

use std::fmt::Debug;

use skeg_client::metadata::{self, Metadata, Value};
use skeg_client::resp::{Backend, Client, ConnectOptions, Hit, IndexSpec, Search};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const STATE: &str = "quickstart.incarnation";

/// Vector i: 1.0 at position i mod 8, and 0.01, 0.02, ... elsewhere.
fn vec(i: u64) -> Vec<f32> {
    (0..8).map(|j| if j == i % 8 { 1.0 } else { 0.01 * (j + 1) as f32 }).collect()
}

fn meta(lang: &str, year: i64) -> Metadata {
    [("lang".to_owned(), Value::from(lang)), ("year".to_owned(), Value::Int(year))].into()
}

fn ids(hits: &[Hit]) -> Vec<u64> {
    let mut v: Vec<u64> = hits.iter().map(|h| h.id).collect();
    v.sort_unstable();
    v
}

fn expect<T: PartialEq + Debug>(step: &str, what: &str, got: T, want: T) -> Result<()> {
    if got == want {
        Ok(())
    } else {
        Err(format!("{step} failed: {what}: got {got:?}, expected {want:?}").into())
    }
}

async fn write(c: &mut Client) -> Result<()> {
    let w = "write";
    let spec = IndexSpec { dim: 8, kind: "tq2".into(), backend: Backend::Disk, l: None, if_not_exists: false };
    c.vindex_create("docs", &spec).await?;
    let info = c.vindex_info("docs").await?.ok_or("write failed: index docs not created")?;
    expect(w, "persistence", info.text("persistence").as_deref(), Some("durable"))?;
    println!("created index docs: dim 8, tq2, disk, durable");

    for i in 1..=6 {
        let lang = if i % 2 == 1 { "en" } else { "it" };
        c.vset("docs", i, &vec(i), Some(&meta(lang, 2018 + i as i64))).await?;
    }
    println!("added vectors 1-6");

    let it = metadata::eq("lang", "it")?;
    let by_lang = Search { with_payload: true, filter: Some(&it), ..Default::default() };
    expect(w, "lang = it", ids(&c.vsearch("docs", &vec(2), 10, &by_lang).await?), vec![2, 4, 6])?;
    println!("lang = it -> [2, 4, 6]");
    let recent = metadata::ge("year", 2023)?;
    let by_year = Search { filter: Some(&recent), ..Default::default() };
    expect(w, "year >= 2023", ids(&c.vsearch("docs", &vec(5), 10, &by_year).await?), vec![5, 6])?;
    println!("year >= 2023 -> [5, 6]");

    // Writing an existing id replaces its vector and its metadata.
    c.vset("docs", 3, &vec(7), Some(&meta("it", 2030))).await?;
    expect(w, "delete 4 found it", c.vdel("docs", 4).await?, true)?;
    println!("updated vector 3, deleted vector 4");
    expect(w, "lang = it", ids(&c.vsearch("docs", &vec(2), 10, &by_lang).await?), vec![2, 3, 6])?;
    println!("lang = it -> [2, 3, 6]");

    std::fs::write(STATE, info.text("incarnation").ok_or("write failed: no incarnation")?)?;
    println!("incarnation saved to {STATE}");
    Ok(())
}

async fn check(c: &mut Client) -> Result<()> {
    let ch = "check";
    let info = c.vindex_info("docs").await?.ok_or("check failed: index docs not found")?;
    let saved = std::fs::read_to_string(STATE).ok();
    expect(ch, "incarnation", info.text("incarnation"), saved)?;
    println!("index docs adopted: same incarnation as before the restart");

    expect(ch, "vector 1", c.vget("docs", 1).await?, Some(vec(1)))?;
    expect(ch, "vector 3", c.vget("docs", 3).await?, Some(vec(7)))?;
    expect(ch, "vector 4", c.vget("docs", 4).await?, None)?;
    println!("vector 3 holds its update, vector 4 is gone");

    let it = metadata::eq("lang", "it")?;
    let by_lang = Search { with_payload: true, filter: Some(&it), ..Default::default() };
    let found = c.vsearch("docs", &vec(3), 10, &by_lang).await?;
    expect(ch, "lang = it", ids(&found), vec![2, 3, 6])?;
    let meta_of = |id| found.iter().find(|h| h.id == id).and_then(Hit::metadata);
    expect(ch, "metadata of 3", meta_of(3), Some(meta("it", 2030)))?;
    expect(ch, "metadata of 2", meta_of(2), Some(meta("it", 2020)))?;
    println!("lang = it -> [2, 3, 6]");
    println!("vector 3 has lang=it year=2030");
    let en = metadata::eq("lang", "en")?;
    let by_en = Search { filter: Some(&en), ..Default::default() };
    expect(ch, "lang = en", ids(&c.vsearch("docs", &vec(1), 10, &by_en).await?), vec![1, 5])?;
    println!("lang = en -> [1, 5]");
    let all = ids(&c.vsearch("docs", &vec(4), 10, &Search::default()).await?);
    expect(ch, "4 deleted", all.contains(&4), false)?;
    Ok(())
}

async fn run(step: &str) -> Result<()> {
    let addr = std::env::var("SKEG_CLIENT__ADDR").unwrap_or_else(|_| "127.0.0.1:6379".into());
    let user = std::env::var("SKEG_CLIENT__USER").map_err(|_| "set SKEG_CLIENT__USER")?;
    let file = std::env::var("SKEG_CLIENT__PASSWORD_FILE").map_err(|_| "set SKEG_CLIENT__PASSWORD_FILE")?;
    let password = std::fs::read_to_string(&file).map_err(|e| format!("password file {file}: {e}"))?;
    // A password file may end with one newline; it is not part of the password.
    let password = password.strip_suffix('\n').unwrap_or(&password).to_owned();
    let opts = ConnectOptions { user: Some(user.clone()), password: Some(password), ..Default::default() };
    let mut c = Client::connect(addr.as_str(), &opts).await?;
    c.capabilities().await?; // remembers the server's payload limit
    println!("connected to {addr} as {user}");
    match step {
        "write" => write(&mut c).await?,
        _ => check(&mut c).await?,
    }
    println!("{step} ok");
    Ok(())
}

#[tokio::main]
async fn main() {
    let step = std::env::args().nth(1).unwrap_or_default();
    if step != "write" && step != "check" {
        eprintln!("usage: quickstart write|check");
        std::process::exit(2);
    }
    if let Err(e) = run(&step).await {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
```

```sh
cd quickstart
cargo run -- write
```

### CLI

The script calls `skeg-cli`, which reads the three variables itself:
`index create`, `vector put` with a `--payload`, `vector search` with
`--filter`, `vector get` and `vector delete`. Save it as `quickstart.sh`.

<!-- file: examples/quickstart/quickstart.sh -->
```sh
#!/bin/sh
# The skeg quickstart through skeg-cli.
#
#     sh quickstart.sh write    create the index, add, search, update, delete
#     sh quickstart.sh check    after a restart: everything is still there
#
# skeg-cli reads its connection settings from the environment itself:
# SKEG_CLIENT__ADDR (IP:PORT, default here 127.0.0.1:6379), SKEG_CLIENT__USER
# and SKEG_CLIENT__PASSWORD_FILE.
set -eu
export LC_ALL=C  # awk writes and reads decimal points, whatever the locale
export SKEG_CLIENT__ADDR="${SKEG_CLIENT__ADDR:-127.0.0.1:6379}"
: "${SKEG_CLIENT__USER:?set SKEG_CLIENT__USER}" "${SKEG_CLIENT__PASSWORD_FILE:?set SKEG_CLIENT__PASSWORD_FILE}"
STATE=quickstart.incarnation
step=${1:-}

fail() { echo "$step failed: $1" >&2; exit 1; }

# Vector i: 1.0 at position i mod 8, and 0.01, 0.02, ... elsewhere.
vec() {
  awk -v i="$1" 'BEGIN { s = "["; for (j = 0; j < 8; j++) s = s (j ? "," : "") (j == i % 8 ? "1.0" : (j + 1) / 100); print s "]" }'
}

# The values of a vector, one per field, as six significant digits.
values() { tr -d '[]' | tr ',' '\n' | awk '{ printf "%.6g ", $1 }'; }

# expect_ids QUERY FILTER IDS: the ids a filtered search finds, sorted.
expect_ids() {
  out=$(skeg-cli vector search docs --vector "$(vec "$1")" --k 10 --filter "$2") || fail "search $2"
  got=$(printf '%s\n' "$out" | tail -n +2 | cut -f1 | sort -n | tr '\n' ' ')
  [ "$got" = "$3 " ] || fail "$2: got [$got], expected [$3]"
  echo "$2 -> [$(echo "$3" | sed 's/ /, /g')]"
}

write() {
  skeg-cli index create docs --dim 8 --kind tq2 --backend disk --persistence durable > /dev/null || fail "create docs"
  info=$(skeg-cli index describe docs) || fail "describe docs"
  printf '%s\n' "$info" | grep -qx 'persistence: durable' || fail "the index is not durable"
  echo "created index docs: dim 8, tq2, disk, durable"

  for i in 1 2 3 4 5 6; do
    if [ $((i % 2)) = 1 ]; then lang=en; else lang=it; fi
    skeg-cli vector put docs "$i" --vector "$(vec "$i")" --payload "lang=$lang year=$((2018 + i))" > /dev/null || fail "put $i"
  done
  echo "added vectors 1-6"

  expect_ids 2 "lang = it" "2 4 6"
  expect_ids 5 "year >= 2023" "5 6"

  # With --payload, writing an existing id replaces its vector and its
  # payload; without it, the old payload stays.
  skeg-cli vector put docs 3 --vector "$(vec 7)" --payload "lang=it year=2030" > /dev/null || fail "update 3"
  [ "$(skeg-cli vector delete docs 4)" = "deleted docs 4" ] || fail "delete 4"
  echo "updated vector 3, deleted vector 4"
  expect_ids 2 "lang = it" "2 3 6"

  printf '%s\n' "$info" | sed -n 's/^incarnation: //p' > "$STATE"
  echo "incarnation saved to $STATE"
}

check() {
  info=$(skeg-cli index describe docs) || fail "index docs not found"
  saved=$(cat "$STATE" 2>/dev/null || true)
  [ "$(printf '%s\n' "$info" | sed -n 's/^incarnation: //p')" = "$saved" ] || fail "the incarnation changed"
  echo "index docs adopted: same incarnation as before the restart"

  [ "$(skeg-cli vector get docs 1 | values)" = "$(vec 1 | values)" ] || fail "vector 1"
  [ "$(skeg-cli vector get docs 3 | values)" = "$(vec 7 | values)" ] || fail "vector 3"
  [ "$(skeg-cli vector get docs 4)" = "(absent)" ] || fail "vector 4"
  echo "vector 3 holds its update, vector 4 is gone"

  out=$(skeg-cli vector search docs --vector "$(vec 3)" --k 10 --filter "lang = it" --with-payload) || fail "search"
  [ "$(printf '%s\n' "$out" | awk -F '\t' '$1 == 3 { print $3 }')" = '"lang=it year=2030"' ] || fail "payload of 3"
  [ "$(printf '%s\n' "$out" | awk -F '\t' '$1 == 2 { print $3 }')" = '"lang=it year=2020"' ] || fail "payload of 2"
  expect_ids 3 "lang = it" "2 3 6"
  echo "vector 3 has lang=it year=2030"
  expect_ids 1 "lang = en" "1 5"
  out=$(skeg-cli vector search docs --vector "$(vec 4)" --k 10) || fail "search"
  printf '%s\n' "$out" | tail -n +2 | cut -f1 | grep -qx 4 && fail "vector 4 is still found"
  return 0
}

case "$step" in
  write | check) ;;
  *) echo "usage: sh quickstart.sh write|check" >&2; exit 2 ;;
esac
echo "server $SKEG_CLIENT__ADDR, user $SKEG_CLIENT__USER"
"$step"
echo "$step ok"
```

```sh
sh quickstart.sh write
```

### Expected output

```text
connected to 127.0.0.1:6379 as ana
created index docs: dim 8, tq2, disk, durable
added vectors 1-6
lang = it -> [2, 4, 6]
year >= 2023 -> [5, 6]
updated vector 3, deleted vector 4
lang = it -> [2, 3, 6]
incarnation saved to quickstart.incarnation
write ok
```

The CLI script's first line is `server 127.0.0.1:6379, user ana` instead: it
does not hold a connection of its own.

## 7. Restart the server

Stop the server with Ctrl-C in the first terminal (or send it `SIGTERM`).
It stops accepting connections, finishes what is running, syncs every
durable index to disk and exits with status 0. Then start it again on the
same data directory, with the same command:

```sh
skeg --data-dir ./data --addr 127.0.0.1:6379 --protocol resp3 \
  --tenant-auth ./auth.kdb --tenant-strict --admin-tenant ops
```

Its second line now counts `1 index`.

## 8. Run the check step

From the same directory as the write step:

```sh
python quickstart.py check     # Python
cargo run -- check             # Rust
sh quickstart.sh check         # CLI
```

Expected output:

```text
connected to 127.0.0.1:6379 as ana
index docs adopted: same incarnation as before the restart
vector 3 holds its update, vector 4 is gone
lang = it -> [2, 3, 6]
vector 3 has lang=it year=2030
lang = en -> [1, 5]
check ok
```

(For the CLI, the first line is again `server 127.0.0.1:6379, user ana`.)
The index, its rows, its metadata, its filters and the deletion all survived
the restart.

## Common errors

Errors from the server are lines of the form `WORD [CODE] reason`; the
[client reference](reference.md#errors) lists them, with what to retry and
the client and server timeouts.

- **`NOAUTH authentication required (server is in strict mode)`**: the
  client connected without a login. Check that `SKEG_CLIENT__USER` and
  `SKEG_CLIENT__PASSWORD_FILE` are exported in this terminal.
- **`WRONGPASS invalid username-password pair`**: the user or the password
  file does not match the auth store.
- **`password file ...: readable by group or others`**: the file's mode is
  not `0600`. Run `chmod 600 ana.pw`.
- **`ERR [EXISTS]` on the write step** (Rust and CLI): the index already
  exists, from an earlier run. Start again from an empty data directory (see
  [cleanup](#cleanup)). The Python client opens an existing index that
  matches its configuration instead.
- **`check failed: index docs not found`**: the server started on another
  data directory, or the write step did not finish. The server's second
  line says how many indexes the data directory holds.
- **`check failed` naming the incarnation**: the index was dropped and
  created again, or `check` ran from a different directory than `write`, so
  it did not find `quickstart.incarnation`.
- **The server does not start because the address is in use**: another
  process, often Redis, listens on 6379. Stop it, or use another port in
  both `--addr` and `SKEG_CLIENT__ADDR`.
- On macOS the server may print a `<jemalloc>` line about
  `background_thread` before its first line; it does not stop the server.

## Cleanup

Stop the server with Ctrl-C, then remove the working directory, with its data,
its auth store and its password files:

```sh
cd .. && rm -rf skeg-quickstart
```

## Next steps

- [Client reference](reference.md): errors, retries, timeouts, limits,
  persistence.
- [Filtered search](filtered-search.md): the filter grammar and how filters
  are served.
- [Multi-tenancy](multi-tenancy.md): tenants, the admin tenant, quotas.
- [Operations](operations.md): graceful shutdown and maintenance.
- [Deployment](deployment.md): durability, and running with a container.
