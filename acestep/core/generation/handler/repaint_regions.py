"""Validation of comma-separated repaint time ranges."""

import math


def parse_repaint_regions(starts, ends):
    """Return paired time ranges; a single end of -1 means until the end."""
    def values(value, default):
        if value is None or str(value).strip() == "":
            return [default]
        result = [float(part.strip()) for part in str(value).split(",")]
        if not all(math.isfinite(number) for number in result):
            raise ValueError("Repaint times must be finite numbers.")
        return result

    start_values = values(starts, 0.0)
    end_values = values(ends, -1.0)
    if len(start_values) != len(end_values):
        raise ValueError("Enter the same number of repaint starts and ends.")
    if len(start_values) == 1 and end_values[0] == -1:
        return [(start_values[0], -1.0)]
    regions = list(zip(start_values, end_values))
    if any(end <= start for start, end in regions):
        raise ValueError("Each repaint end must be later than its start.")
    return regions
