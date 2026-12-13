# Download rules: decide skip, resume or restart, and keep archive entries inside the target folder.
from enum import StrEnum
from pathlib import PurePosixPath, PureWindowsPath


class Action(StrEnum):
    SKIP = "SKIP"
    RESUME = "RESUME"
    RESTART = "RESTART"


def plan_download(
    final_size: int | None, partial_size: int | None, expected: int
) -> tuple[Action, int]:
    if expected == 0:
        # Commit-pinned archives have no known size, and codeload byte ranges are not reliable.
        return (Action.SKIP, 0) if final_size else (Action.RESTART, 0)
    if final_size == expected:
        return Action.SKIP, 0
    if partial_size and partial_size <= expected:
        return Action.RESUME, partial_size
    return Action.RESTART, 0


def safe_member(name: str) -> PurePosixPath | None:
    normalized = name.replace("\\", "/")
    if normalized.startswith("/"):
        return None

    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    if any(part == ".." or PureWindowsPath(part).drive for part in parts):
        return None
    return PurePosixPath(*parts[1:])
