"""Integer validation for the SM120 prefill model."""


def require_pos_int(value: object, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"Expected positive int for {label}, got {value!r}")
    return value


def require_nonneg_int(value: object, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"Expected non-negative int for {label}, got {value!r}")
    return value
