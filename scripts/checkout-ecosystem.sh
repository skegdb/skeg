#!/usr/bin/env bash
# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0
# Compatibility entrypoint for candidate workflows; no remote checkout needed.
set -euo pipefail
exec python3 "$(dirname "$0")/check-ecosystem.py"
