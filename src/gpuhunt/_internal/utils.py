import logging
import os
import sys
from typing import TypeVar


def configure_logging() -> None:
    """
    Configures logging for the CLI: gpuhunt's loggers at `GPUHUNT_LOG_LEVEL` (INFO by default),
    and those of its dependencies at `GPUHUNT_ROOT_LOG_LEVEL` (WARNING by default).
    """
    logging.basicConfig(
        level=os.getenv("GPUHUNT_ROOT_LOG_LEVEL", "WARNING").upper(),
        stream=sys.stdout,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    logging.getLogger("gpuhunt").setLevel(os.getenv("GPUHUNT_LOG_LEVEL", "INFO").upper())


T = TypeVar("T")


def get_or_error(v: T | None, name: str = "value") -> T:
    """
    Unpacks an optional value. Used to denote that None is not possible in the current context.
    """
    if v is None:
        raise ValueError(f"Expected {name} to be set")
    return v


def parse_compute_capability(
    value: str | tuple[int, int] | None,
) -> tuple[int, int] | None:
    if isinstance(value, str):
        major, minor = value.split(".")
        return int(major), int(minor)
    return value


def to_camel_case(snake_case: str) -> str:
    words = snake_case.split("_")
    words = list(filter(None, words))
    words[1:] = [word[:1].upper() + word[1:] for word in words[1:]]
    return "".join(words)
