"""Exception types raised by commoditiesq."""


class CommoditiesQError(Exception):
    """Base class for every error commoditiesq raises."""


class SchemaError(CommoditiesQError, ValueError):
    """A frame does not match its dataset's canonical schema."""
