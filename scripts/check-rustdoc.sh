#!/usr/bin/env bash
# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0
# Rustdoc at -D warnings for every workspace member, default features and
# every feature but avx512, one crate at a time.
#
# Per crate and not --workspace: the crates enable different features, so
# the union --workspace documents is not what any one crate publishes. Both
# configurations because a link to a feature-gated item
# resolves under --all-features and breaks in the published docs, which are
# built with the defaults; failpoint.rs had three of those.
set -euo pipefail
cd "$(dirname "$0")/.."

# The members and their features come from cargo itself, so a crate or a
# feature added to the workspace is documented without anyone editing this
# script. `avx512` is left out of the full set: its kernels need Rust 1.89,
# above the MSRV this runs on, and are documented by the x86 job's toolchain.
members=$(cargo metadata --locked --no-deps --format-version 1 \
    | python3 -c 'import json, sys; print("\n".join(sorted(p["name"] for p in json.load(sys.stdin)["packages"])))')
full_features() {
    cargo metadata --locked --no-deps --format-version 1 | python3 -c '
import json, sys
p = next(p for p in json.load(sys.stdin)["packages"] if p["name"] == sys.argv[1])
print(",".join(sorted(f for f in p["features"] if f != "avx512")))' "$1"
}
[ -n "$members" ] || { echo "no workspace members from cargo metadata" >&2; exit 2; }

failed=0
err=$(mktemp)
trap 'rm -f "$err"' EXIT
for crate in $members; do
    all=$(full_features "$crate")
    for features in "" "--features=$all"; do
        [ "$features" = "--features=" ] && continue
        # shellcheck disable=SC2086
        if ! RUSTDOCFLAGS="-D warnings" cargo doc -p "$crate" --no-deps --locked $features >/dev/null 2>"$err"; then
            echo "rustdoc failed: $crate ${features:-default}" >&2
            grep -E "^(error|warning)|-->" "$err" >&2 || true
            failed=1
        fi
    done
done
[ "$failed" -eq 0 ] && echo "rustdoc: $(echo "$members" | wc -l | tr -d ' ') crates clean at -D warnings, default and every feature but avx512"
exit "$failed"
