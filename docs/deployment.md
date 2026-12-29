# Deploy Skeg

Run Skeg on a single node with a local filesystem that supports advisory locks.
Give each writable instance its own data directory on persistent storage. Make
changes through the server. Skeg does not support NFS or SMB for its data store.

Skeg does not provide replication or automatic failover. Keep a verified
backup and plan for an outage when replacing or upgrading the server. See
[server configuration](configuration.md) for startup settings and
[store conversion](operations.md#a-store-written-by-an-older-skeg) for an
upgrade from 0.7.

## Tenant exposure and resource limits

Use RESP with `--tenant-auth /auth/auth.kdb`, `--tenant-strict` and
`--admin-tenant ops`. Substitute the name of your admin tenant for `ops`.
Create separate [application and operator accounts](quickstart.md#2-create-the-logins)
and restrict access to the auth store to the service account.

Keep the plaintext listener on loopback or a private network. Terminate TLS
at a proxy when clients connect across a network that requires encryption.
The native protocol supports unauthenticated single-tenant access and belongs
on a trusted network. Skeg refuses to start the native listener when tenant
authentication is configured.

Set `max_vectors` and `max_disk_bytes` for each tenant. Set a separate limit
on the filesystem or volume and monitor free space. The logical quotas do
not cover all on-disk files, including temporary files from maintenance.
On Linux, use a cgroup to limit process memory.

Use bounded retries with a deadline when a client receives `BACKPRESSURE`.
Skeg limits failed logins per source IP. Behind a TCP proxy, connections can
share the proxy's source IP, so set connection limits at the proxy as well.

## Deploy with Docker Compose

Download [compose.yaml](examples/deployment/compose.yaml) into a deployment
directory. Place the auth store at `./auth/auth.kdb` beside it. The container
runs as UID/GID 1000. Make the auth file readable to that account and keep
the directory private. The service account also needs write access to the
directory if Skeg manages quotas there.

The example uses strict tenant authentication, keeps data in a named volume
and leaves the database port unpublished on the host. Run your application
on the same trusted Compose network and connect to `skeg:6379`. Authenticate
each connection using the application's tenant credentials.

Set `SKEG_VERSION` to the image tag you have verified for deployment. Then
validate the Compose file and start Skeg.

```sh
export SKEG_VERSION=0.8.2
docker compose config --quiet
docker compose up -d skeg
docker compose ps skeg
```

If Skeg exits or the container stays unhealthy, inspect
`docker compose logs skeg` for configuration and recovery errors. When an
application service in the same Compose project should wait for Skeg to
start, add this dependency to that service.

```yaml
depends_on:
  skeg:
    condition: service_healthy
```

Use `docker compose stop skeg` to stop the server. Keep the named volume
when replacing or stopping the container. Adjust `stop_grace_period` to
give your store time for the [shutdown sequence](#durability-and-recovery).

## Container health

The image tests whether it can open a TCP connection to the bound address.
Skeg binds after opening and recovering the shards. A successful check
indicates listener readiness. Before routing traffic, authenticate and read
a known key or query a known index to verify application readiness.

The check is `skeg healthcheck`. It reads the bound address from
`SKEG_LISTEN_FILE` (`/tmp/skeg.listen` in the image) and falls back to
`SKEG_ADDR`. The image has no shell, so `docker exec` runs only `skeg`.
The image allows 120 seconds before failed checks count towards its
unhealthy status. A large store may take longer to recover, so give your
supervisor a startup allowance based on your store.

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

2. Copy the [server configuration](examples/haproxy.cfg) to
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
[client configuration](examples/haproxy-client.cfg). Replace
`skeg.example.com` in both places and point `ca-file` at the CA that signed the
server's certificate. HAProxy refuses a certificate from another CA or for
another name. Then connect the client to `127.0.0.1:6379`, as in the
[quickstart](quickstart.md#4-point-the-client-at-the-server).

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

## Durability and recovery

On SIGTERM, Skeg stops accepting requests, closes idle connections and
drains accepted work before completing maintenance and flushing the shards.
`SKEG_SHUTDOWN_TIMEOUT_MS` limits the time spent draining connections.
Allow additional time for maintenance and disk I/O. Check the exit status
and logs before copying files. A forced kill cannot certify the final flush.

Stop writers and wait for a successful shutdown before copying the data
root, auth store and quota sidecar. Restore into a separate directory and
run checks on known data before switching traffic. Keep the old binary with
the backup. An older binary may refuse a store written by a newer release.
See the [backup procedure](operations.md#backup-boundary) and
[shutdown guidance](operations.md#graceful-shutdown).
