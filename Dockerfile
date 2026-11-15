# syntax=docker/dockerfile:1.7

# ---------- builder ----------------------------------------------------------
# RUST_VERSION defaults to the workspace MSRV. The AVX-512 kernels need 1.89,
# so the avx512 image passes --build-arg RUST_VERSION=1.89.
ARG RUST_VERSION=1.88
FROM rust:${RUST_VERSION}-bookworm AS builder
WORKDIR /src

# Empty for the default image. Set to `avx512` to compile the AVX-512 kernels
# in as well; they still select themselves only after a runtime CPU check, so
# the resulting binary runs on any x86_64 machine.
ARG CARGO_FEATURES=

# Build from the restricted, locked server graph. The root workspace's vendored
# SDK adapters are not dependencies of the shipped RESP3 server image.
COPY docker/Cargo.toml ./Cargo.toml
COPY docker/Cargo.lock ./Cargo.lock
# Each published crate's LICENSE and NOTICE are symlinks to these two.
COPY LICENSE NOTICE ./
COPY crates ./crates

RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo build --release --locked \
        --bin skeg -p skeg-server --features tenant-auth \
        ${CARGO_FEATURES:+--features $CARGO_FEATURES} && \
    cp target/release/skeg /usr/local/bin/skeg && \
    strip /usr/local/bin/skeg

# ---------- runtime ----------------------------------------------------------
FROM debian:bookworm-slim AS runtime

# The commit this image was built from, as a label, so a receipt can bind the
# image it ran to a source tree instead of to a tag that anything can move:
#   docker build --build-arg SOURCE_SHA=$(git rev-parse HEAD) -t skeg:<tag> .
# `scripts/check-compose-healthcheck.py --require-source-binding` refuses an
# image whose label does not name the checkout it is certifying.
ARG SOURCE_SHA=unknown
LABEL org.skegdb.source.sha=$SOURCE_SHA \
      org.opencontainers.image.revision=$SOURCE_SHA

RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates && \
    rm -rf /var/lib/apt/lists/* && \
    groupadd --system --gid 1000 skeg && \
    useradd  --system --uid 1000 --gid 1000 --create-home --home /var/lib/skeg skeg && \
    mkdir -p /var/lib/skeg && \
    chown -R skeg:skeg /var/lib/skeg

COPY --from=builder /usr/local/bin/skeg  /usr/local/bin/skeg

USER skeg
WORKDIR /var/lib/skeg
VOLUME ["/var/lib/skeg"]

# The public server image is the one RESP3 binary. It is single-tenant with
# no tenant flags, strict multi-tenant with --tenant-auth --tenant-strict.
EXPOSE 6379

# Docker's default is already SIGTERM; spelling it here makes the image's
# durable shutdown contract part of its metadata rather than an assumption.
STOPSIGNAL SIGTERM

# Listen on all interfaces so Docker port publishing can reach the service.
# Without strict tenant auth the binary refuses this non-loopback bind unless
# the operator explicitly opts in to unauthenticated networking. Production
# invokes this image with --tenant-auth /auth/auth.kdb --tenant-strict.
ENV SKEG_ADDR=0.0.0.0:6379 \
    SKEG_DATA_DIR=/var/lib/skeg \
    RUST_LOG=info

# A connection accepted is a store recovered: both bind paths open and recover
# every shard BEFORE the listener binds, so this answers "ready", not just
# "the process exists". A connect needs no client in the image (there is no
# redis-cli, curl or nc in debian:bookworm-slim) and is wire-agnostic, so it
# holds under --protocol native too.
#
# The endpoint is the one the listener actually bound: the server writes it to
# SKEG_LISTEN_FILE after the bind, which is the only place it is known -
# `--addr` overrides SKEG_ADDR, and `--protocol` changes its default. SKEG_ADDR
# is the fallback for a container whose entrypoint was replaced. Either way the
# address is normalised the way bash needs it: no brackets, and a wildcard bind
# probed on the loopback of its family.
#
# start-period covers recovery of a large store: until it ends a failing check
# does not count against retries.
ENV SKEG_LISTEN_FILE=/tmp/skeg.listen
HEALTHCHECK --interval=10s --timeout=3s --start-period=120s --retries=3 \
    CMD bash -c 'h=""; p=""; if [ -n "${SKEG_LISTEN_FILE:-}" ] && [ -r "${SKEG_LISTEN_FILE}" ]; then read -r h p < "${SKEG_LISTEN_FILE}"; fi; if [ -z "$h" ] || [ -z "$p" ]; then h=${SKEG_ADDR%:*}; p=${SKEG_ADDR##*:}; fi; h=${h#[}; h=${h%]}; case "$h" in ""|0.0.0.0) h=127.0.0.1;; ::|0:0:0:0:0:0:0:0) h=::1;; esac; exec 3<>/dev/tcp/$h/$p'

ENTRYPOINT ["/usr/local/bin/skeg"]
