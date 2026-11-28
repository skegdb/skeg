# Quickstart: a durable vector index with a login

Create a user, add vectors with metadata and search with a filter. Then
restart Skeg and verify that an update and a deletion survived. Use one
client throughout the exercise. The Python, Rust and CLI examples use the
same records and check the same results.

## 1. Install the server and the CLI

Install the [Skeg server](../README.md#install) and `skeg-cli` 0.2.0.
The CLI creates the login even if you choose Python or Rust for the search.
You need two terminals, `openssl` and a free port on `127.0.0.1:6379`.
If the first-search demo is still running, stop it before starting this one.

```sh
cargo install skeg-cli --version 0.2.0 --locked
```

## 2. Create the logins

In the first terminal, create a fresh working directory. Use an administrator
named `root` in tenant `ops` and an application user named `ana` in tenant
`acme`. The commands create password files readable only by their owner.

```sh
mkdir skeg-quickstart && cd skeg-quickstart
```

<!-- quickstart: auth -->
```sh
(umask 077; openssl rand -hex 16 > root.pw; openssl rand -hex 16 > ana.pw)
skeg-cli auth init --store auth.kdb --admin-user root --admin-tenant ops --password-file root.pw
skeg-cli auth user create --store auth.kdb --user ana --tenant acme --password-file ana.pw
```

Save the path printed by `pwd` so you can use the same directory from
the second terminal.

## 3. Start the server

Start Skeg in the first terminal. If you extracted the release archive, use
the path to that `skeg` executable. The server requires a login on each
connection and keeps the store in `./data`.

<!-- quickstart: server -->
```sh
skeg --data-dir ./data --addr 127.0.0.1:6379 --protocol resp3 \
  --tenant-auth ./auth.kdb --tenant-strict --admin-tenant ops
```

Expect the startup message to show `127.0.0.1:6379` and `resp3`. The
data-directory line should report zero indexes for a fresh store.

## 4. Point the client at the server

In the second terminal, enter the `skeg-quickstart` directory you created.
The examples read the connection settings and password file from these
environment variables.

```sh
export SKEG_CLIENT__ADDR=127.0.0.1:6379
export SKEG_CLIENT__USER=ana
export SKEG_CLIENT__PASSWORD_FILE="$PWD/ana.pw"
```

## 5. Add and search vectors

Choose one client. Save the linked example files in the indicated locations
inside `skeg-quickstart`. Run the commands from `skeg-quickstart` in both
steps so the example can find its local state file.

### Python

Save [quickstart.py](examples/quickstart/quickstart.py) as `quickstart.py`.
Use Python 3.10 or later.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install skeg==0.3.0
python quickstart.py write
```

### Rust

Save [Cargo.toml](examples/quickstart/rust/Cargo.toml) as `rust/Cargo.toml`
and [main.rs](examples/quickstart/rust/src/main.rs) as `rust/src/main.rs`.

```sh
cargo run --manifest-path rust/Cargo.toml -- write
```

### CLI

Save [quickstart.sh](examples/quickstart/quickstart.sh) as `quickstart.sh`.
The script uses a POSIX shell and `awk`.

```sh
sh quickstart.sh write
```

The example creates a durable disk index named `docs` and inserts six
vectors. Each vector carries `lang` and `year` in its payload. The first
filter finds IDs 2, 4 and 6. The script then updates ID 3 to match that same
filter and deletes ID 4. Look for these lines in the output.

```text
lang = it -> [2, 4, 6]
year >= 2023 -> [5, 6]
updated vector 3, deleted vector 4
lang = it -> [2, 3, 6]
write ok
```

The script also saves the index's incarnation in `quickstart.incarnation`.
That identifier lets the next step check that the same index reopened.

## 6. Restart and verify the data

Press Ctrl-C in the first terminal and wait for Skeg to exit successfully.
Start it again with the command in [Start the server](#3-start-the-server)
and the same data directory. The startup message should now report one
index.

In the second terminal, repeat the command for the same client with
`check` in place of `write`.

| Client | Command |
| --- | --- |
| Python | `python quickstart.py check` |
| Rust | `cargo run --manifest-path rust/Cargo.toml -- check` |
| CLI | `sh quickstart.sh check` |

Look for these lines. The example also checks that ID 3 has its updated
vector and metadata and that ID 4 is absent.

```text
index docs adopted: same incarnation as before the restart
vector 3 holds its update, vector 4 is gone
lang = it -> [2, 3, 6]
check ok
```

## Common errors

- **Address already in use:** use another free port in both `--addr` and
  `SKEG_CLIENT__ADDR`.
- **`NOAUTH` or `WRONGPASS`:** check the exported username and password
  file. Check that the server opened the auth store created in this guide.
- **Password file permissions:** run `chmod 600 ana.pw`.
- **Index already exists during `write`:** use a fresh exercise directory.
- **Index or incarnation missing during `check`:** use the same server
  data directory and run the client from the directory that contains
  `quickstart.incarnation`.

## Cleanup

Stop Skeg with Ctrl-C. If you created `skeg-quickstart` only for this
exercise, remove that directory when you no longer need the store or
password files.

## Next steps

- [Filtered search](filtered-search.md) explains the filter grammar.
- [Multi-tenancy](multi-tenancy.md) covers tenant authentication and quotas.
- [Deployment](deployment.md) covers network access, TLS and shutdown.
