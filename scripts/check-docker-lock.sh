#!/usr/bin/env bash
# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0
# The image builds from its own manifest and lockfile (docker/Cargo.toml,
# docker/Cargo.lock) with --locked. Rebuilds that layout from the
# Dockerfile's COPY lines and fails when the lockfile no longer matches
# the crates, which the workspace's own lockfile does not show.
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp docker/Cargo.toml "$work/Cargo.toml"
cp docker/Cargo.lock "$work/Cargo.lock"
cp -R crates "$work/crates"
if ! (cd "$work" && cargo metadata --locked --format-version 1 >/dev/null); then
    echo "docker/Cargo.lock is out of date: regenerate it from docker/Cargo.toml" >&2
    exit 1
fi
echo "ok: docker/Cargo.lock matches the crates"
