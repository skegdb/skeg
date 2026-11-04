# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0

"""Parse kernel counters, not only Docker configuration or shell exit status."""
import re


def validate(text, limit_mib):
    maximum = re.search(r"^memory.max:\n(\d+)\s*$", text, re.MULTILINE)
    peak = re.search(r"^memory.peak:\n(\d+)\s*$", text, re.MULTILINE)
    # What the cgroup held when the gate finished, beside the high-water mark:
    # a peak says what the run cost at its worst, current says what it was
    # still holding, and a gate that reports only the first cannot tell a run
    # that gave its memory back from one that did not.
    current = re.search(r"^memory.current:\n(\d+)\s*$", text, re.MULTILINE)
    assert current, "missing kernel memory.current"
    assert maximum and peak, "missing kernel memory limit/peak"
    assert int(maximum[1]) == limit_mib * 1024 * 1024, "wrong kernel cgroup limit"
    assert 0 < int(peak[1]) <= int(maximum[1]), "invalid cgroup peak"
    assert "memory.events:\n" in text, "missing memory events"
    events = dict((key, int(value)) for key, value in re.findall(
        r"^(\w+) (\d+)$", text.split("memory.events:\n", 1)[1], re.MULTILINE))
    # The test child could be OOM-killed while PID 1 (the shell) survives.
    assert events.get("oom") == 0 and events.get("oom_kill") == 0, "cgroup OOM event"
    assert events.get("oom_group_kill", 0) == 0, "cgroup group OOM event"
    assert int(current[1]) <= int(maximum[1]), "invalid cgroup current"
    # `max` counts how many times the group ran into its limit. It is recorded
    # and not asserted: writing hundreds of megabytes of log charges page cache
    # to the same group, and the kernel dropping that cache at the limit is it
    # working. What a case OWNS is judged where the cost can be attributed -
    # per phase, inside the test, against `memory.stat`'s anon.
    receipt = dict(memory_max_bytes=int(maximum[1]), memory_peak_bytes=int(peak[1]),
                   memory_current_bytes=int(current[1]), memory_events=events)
    if "memory.stat:\n" in text:
        stat = dict((key, int(value)) for key, value in re.findall(
            r"^(\w+) (\d+)$", text.split("memory.stat:\n", 1)[1], re.MULTILINE))
        receipt["memory_stat_anon_bytes"] = stat.get("anon")
        receipt["memory_stat_file_bytes"] = stat.get("file")
    return receipt
