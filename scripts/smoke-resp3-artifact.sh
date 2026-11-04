#!/usr/bin/env bash
# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0
# Common stateful contract for extracted tarballs and exact OCI images.
set -euo pipefail
exec python3 "$(dirname "$0")/smoke-resp3-artifact.py" "$@"
