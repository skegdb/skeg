# Deploy Skeg

Run Skeg on a single node with a local filesystem that supports advisory
locks. Assign each writable instance its own data directory and keep that
directory on persistent storage. Use the Skeg server to make changes to the
store. NFS and SMB are outside the supported storage setup.

Look up startup options and environment precedence in
[server configuration](../reference/configuration.md). For an existing store
that needs conversion, follow [upgrade a store](upgrading.md).

Skeg does not provide replication or automatic failover. Multiple read-only
processes over a completed store do not form a replicated service.

## Plan for shutdown and recovery

A normal shutdown stops admission, drains accepted work and synchronises the
shards. Give the supervisor time to complete that sequence. The setting
`SKEG_SHUTDOWN_TIMEOUT_MS` bounds connection draining; it does not bound disk I/O
or the total shutdown time. See [operations](operations.md#graceful-shutdown)
for service examples.

Check the exit status and final logs. A non-zero exit means shutdown could not
certify all its barriers. An acknowledgement during normal operation should not
be confused with a successful final filesystem sync: recovery after a process
crash and survival of power loss depend on the operation's durability policy.

Follow [backup and restore](backup-and-restore.md) to copy a stopped store and
check it before switching traffic. Keep the original binary with the backup;
a newer on-disk format may not be readable by an older executable.

## Container health

The image's health check connects to the address on which Skeg is listening.
The listener opens only after the shards have opened and recovery has finished.
A successful check therefore tells you the listener is reachable after startup;
it does not check every index or certify data integrity.

The check is `skeg healthcheck`, which exits 0 when the server accepts
connections. Since 0.8.2 the image has no shell: `docker exec` runs only `skeg`,
and a custom check that calls `bash` must call `skeg healthcheck`.

The server records its bound address in `SKEG_LISTEN_FILE`, set to
`/tmp/skeg.listen` in the image. The check uses that address, falling back to
`SKEG_ADDR` when the file is absent. This also handles an address supplied by
`--addr` and IPv4 or IPv6 loopback.

The image allows a 120-second startup period before failed checks count towards
its unhealthy status. Large stores may need longer to recover. Set your
supervisor's startup allowance accordingly.

### Run an authenticated container

Download [compose.yaml](../examples/deployment/compose.yaml) into a deployment
directory. Place an existing account store at `./auth/auth.kdb` beside it.
Create an application login in its own tenant and an operator login in the
`ops` tenant before starting the server. Edit `SKEG_ADMIN_TENANT` if your
admin tenant has another name.

```yaml
services:
  skeg:
    image: "ghcr.io/skegdb/skeg:${SKEG_VERSION:?Set SKEG_VERSION to a tested image tag}"
    environment:
      SKEG_ADDR: "0.0.0.0:6379"
      SKEG_DATA_DIR: /var/lib/skeg
      SKEG_TENANT_AUTH: /auth/auth.kdb
      SKEG_TENANT_STRICT: "1"
      SKEG_ADMIN_TENANT: ops
    volumes:
      - skeg-data:/var/lib/skeg
      - ./auth:/auth
    stop_grace_period: 2m

volumes:
  skeg-data:
```

The image runs as UID/GID 1000. Make the account file readable by that
service user and keep the auth directory private. The directory must allow
quota sidecar updates when you manage quotas. See
[authentication and tenants](../guides/multi-tenancy.md#start-a-server-that-requires-a-login).

Set `SKEG_VERSION` to the image tag you have verified for your deployment.
Then validate the Compose file and start the service:

```sh
docker compose config --quiet
docker compose up -d skeg
docker compose ps skeg
```

Expect the service to report `healthy` once the TCP check succeeds. If it
stays unhealthy or exits, inspect `docker compose logs skeg` for startup
or recovery errors. The named volume keeps the data when the container is
replaced. Keep that volume when stopping or replacing the service.

An application in the same Compose network connects to `skeg:6379` and
authenticates each connection. The example leaves the database port unpublished
on the host. In the application's service definition, add this dependency
if both services run in the same Compose project:

```yaml
depends_on:
  skeg:
    condition: service_healthy
```

The dependency waits for the TCP check. Have the application confirm login
and read a known key or index before routing traffic to it. See
[startup and recovery](operations.md#check-startup-and-recovery).

Stop the service with `docker compose stop skeg`. The grace period shown is
an example. Set it from observed shutdown time on your deployment so the
server can drain connections, join maintenance and sync its files. See
[graceful shutdown](operations.md#graceful-shutdown).

## Tenant exposure and resource limits

Enable tenant authentication with `--tenant-auth /auth/auth.kdb`,
`--tenant-strict` and `--admin-tenant admin`. Use unique production credentials, never
example credentials. Restrict the auth store to its service account.
The native listener is an unauthenticated single-tenant interface and belongs
only on a trusted network. Bind the RESP3 backend to loopback when terminating
TLS on the same host. Do not publish its plaintext port externally.
A server configured with a tenant backend refuses to start on the native
protocol.

Password checks use a bounded blocking pool shared by listeners and reserve
their working set against the same memory governor as requests and maintenance.
Saturation returns BACKPRESSURE before hashing; clients should use bounded
backoff with a request deadline, not unbounded retries. Per-IP failed-login
limits remain active. A TCP proxy makes its own source IP visible to the server,
so apply connection limits at the proxy as well and account for shared-IP limits.

`max_vectors` and `max_disk_bytes` are enforced logical quotas. Set both for each
tenant. Set a separate volume limit and monitor free space for graph files,
logs, obsolete records and temporary maintenance files. On Linux, set and
monitor the process memory limit through cgroups.

## TLS

Skeg speaks plain TCP. A proxy in front of it, such as HAProxy, adds TLS.
Clients that support TLS connect to the proxy. The Skeg clients and
`skeg-cli` do not support it yet: they connect to a second proxy on their own
machine, which opens the TLS connection for them.

### On the server

1. Get a certificate for the name clients connect to. Put the certificate, any
   intermediate certificates and the private key in one PEM file, readable
   only by the user that starts HAProxy.

   ```sh
   (umask 077; cat fullchain.pem privkey.pem > /etc/haproxy/tls/skeg.pem)
   ```

2. Copy the [server configuration](../examples/haproxy.cfg) to
   `/etc/haproxy/haproxy.cfg`. It accepts TLS 1.3 on port 6380 and forwards to
   Skeg on `127.0.0.1:6379`. HAProxy must share Skeg's network namespace;
   otherwise, set a private address that only the proxy can reach.

3. Check the file, then reload HAProxy.

   ```sh
   haproxy -c -f /etc/haproxy/haproxy.cfg
   ```

Open port 6380 in the firewall and keep 6379 closed. Keep `--tenant-auth` and
`--tenant-strict` on: TLS protects the connection and does not log anyone in.

`timeout tunnel` is how long a connection may stay silent. A consolidate or an
`ALTER` sends nothing until it ends, so keep the value above your longest one,
or the proxy closes the connection before the answer comes.

Renew the certificate before it expires. HAProxy reads it at start, so rebuild
the PEM file and reload after each renewal.

### From a client with TLS

`redis-cli` built with TLS checks the server's certificate against `--cacert`.
It does not check the name in the certificate, so give it a private CA that
signs only your servers.

```sh
redis-cli --tls --cacert ca.pem --sni skeg.example.com \
  -h skeg.example.com -p 6380 --user ana --askpass ping
```

### From a Skeg client

Run HAProxy beside the application with the
[client configuration](../examples/haproxy-client.cfg). Replace
`skeg.example.com` in both places and point `ca-file` at the CA that signed the
server's certificate. HAProxy refuses a certificate from another CA or for
another name. Then connect the client to `127.0.0.1:6379`, as in the
[quickstart](../guides/quickstart.md).

Any process on that machine can reach the local port, so the login still
matters.

### Post-quantum key exchange

With OpenSSL 3.5 or later on both sides, HAProxy agrees on the
`X25519MLKEM768` hybrid by default. A `curves` option that leaves it out turns
it off. To see what a connection uses:

```sh
openssl s_client -connect skeg.example.com:6380 -servername skeg.example.com \
  -brief </dev/null
```

Look for `Negotiated TLS1.3 group: X25519MLKEM768`.
