#!/usr/bin/env bash
# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
exec python3 "$(dirname "$0")/check-payload-memory-cgroup.py" "$@"
