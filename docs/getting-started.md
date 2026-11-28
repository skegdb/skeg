# Getting started

Start Skeg on your machine, write a key and try a vector search. Install the
[server](../README.md#install) and have `redis-cli` available. Use a fresh
directory and a free port on loopback for this unauthenticated exercise.

## Run

From a new working directory, start the server. If you extracted an
archive, replace `skeg` with the path to the extracted executable.

```sh
skeg --data-dir ./data --addr 127.0.0.1:6379
```

The startup message shows the address and protocol. The data-directory
line reports the path and the number of indexes it contains. If the count
is unexpected, check the directory or mounted volume before writing data.

## Write and read a key

In a second terminal, connect over RESP3 and set a value.

```text
$ redis-cli -3 -h 127.0.0.1 -p 6379
> SET greeting "hello"
OK
> GET greeting
"hello"
```

See [Redis compatibility](reference.md#redis-compatibility) for the
supported command subset.

## Search two vectors

Run the [first vector search](../README.md#first-vector-search) against
the same server. The example uses two fixed vectors and Python's `redis`
package. It prints the nearest vector's ID and shows how to remove the
example index.

When you have finished, stop Skeg with Ctrl-C in the first terminal.
The data remains in `./data`. Delete that directory only if you created
it for this exercise and no longer need its contents.

## Next steps

- [Quickstart with a login](quickstart.md) creates a durable index,
  filters by metadata and verifies the data after a restart.
- [Configuration](configuration.md) gives YAML and TOML examples and
  shows how to check the settings before startup.
- [Command reference](reference.md) covers protocol capabilities,
  errors and index options.
- [Deployment](deployment.md) explains authentication and TLS for
  network access.
