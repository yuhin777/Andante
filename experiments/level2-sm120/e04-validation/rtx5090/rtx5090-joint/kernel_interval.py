"""Read the sole kernel completion callback from a fresh single-kernel process."""

import re


def observed_interval(log, total):
    lines = [line for line in log.splitlines() if line.startswith("observed_kernel_uid=")]
    if len(lines) != 1:
        raise ValueError(f"Expected one observed kernel retirement, found {len(lines)}")
    match = re.fullmatch(r"observed_kernel_uid=1 first_issue=(\d+) retired=(\d+)", lines[0])
    if not match:
        raise ValueError(f"Unexpected completion record: {lines[0]}")
    first, retired = map(int, match.groups())
    if not 0 <= first < retired <= total:
        raise ValueError(f"Invalid issue/retirement/total interval: {first}/{retired}/{total}")
    return {"first_issue": first, "retired": retired, "active_cycles": retired - first}
