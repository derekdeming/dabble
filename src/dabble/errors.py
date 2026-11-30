"""Explicit failures; no backend substitution or automatic optimizer retry."""


class ContractError(ValueError):
    """Inputs violate the declared training contract."""


class UpdateError(RuntimeError):
    """An optimizer outcome is uncertain; discard or explicitly recover the trainer."""
