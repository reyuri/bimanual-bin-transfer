"""Minimal extraction of the action contract. Inputs use physical units."""
GRIP = {7, 15}


def decode(chunk, issued, previous=None, execute=16, fade=5):
    """Each 18-joint residual shares the same issued anchor. Grippers are absolute.

    previous is the last decoded, absolute prediction. Returns the new chunk
    before robot-specific limit checks. This example does not drive hardware.
    """
    if not (0 < execute <= len(chunk) and 0 <= fade <= execute):
        raise ValueError("Invalid chunk sizes")
    if previous is not None and len(previous) < execute + fade:
        raise ValueError("No overlapping tail")
    if len(issued) != 20 or any(len(v) != 20 for v in chunk):
        raise ValueError("Expected 20 channels")
    out = []
    for t, row in enumerate(chunk):
        target = []
        for j, value in enumerate(row):
            if j in GRIP:
                target.append(min(1., max(0., value)))
                continue
            q = issued[j] + value
            if previous is not None and t < fade:
                a = (t + 1) / fade
                q = (1 - a) * previous[execute + t][j] + a * q
            target.append(q)
        out.append(target)
    return out
