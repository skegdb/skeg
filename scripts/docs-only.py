#!/usr/bin/env python3
# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0
"""Whether a change touches only paths no build or test reads.

Reads the changed paths, one per line, and prints `true` when every one is
documentation or repository configuration outside the build, `false`
otherwise. An empty list is `false`: a diff that could not be computed must
build.
"""

import re
import sys

NO_BUILD = re.compile(
    r"^(docs/|assets/|releases/"
    r"|README\.md$|CHANGELOG\.md$|SECURITY\.md$|CONTRIBUTING\.md$"
    r"|\.github/dependabot\.yml$|\.gitignore$)"
)


def docs_only(paths):
    return bool(paths) and all(NO_BUILD.match(p) for p in paths)


if __name__ == "__main__":
    paths = [line.strip() for line in sys.stdin if line.strip()]
    print("true" if docs_only(paths) else "false")
