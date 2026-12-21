"""Helpers for confining file deletion to an allowed directory."""

from pathlib import Path


def resolve_within_directory(candidate, allowed_directories):
    """Return the resolved candidate if it is strictly inside an allowed directory.

    Both the candidate and the allowed directories are resolved first, so
    ``..`` segments and symlinks pointing outside an allowed directory are
    rejected. An allowed directory itself is never returned: deleting a
    whole models directory must not be possible through the cleaner.
    """
    try:
        resolved = Path(candidate).expanduser().resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    for directory in allowed_directories:
        try:
            root = Path(directory).expanduser().resolve()
        except (OSError, RuntimeError, ValueError):
            continue
        if resolved != root and resolved.is_relative_to(root):
            return resolved
    return None


def resolve_child_file(directory, filename):
    """Return ``directory / filename`` if filename is a plain file name.

    Any directory component (``../``, an absolute path, or a separator) is
    rejected, as is a symlink whose target leaves ``directory``.
    """
    if not filename or "/" in filename or "\\" in filename:
        return None
    try:
        if Path(filename).name != filename or filename in (".", ".."):
            return None
        root = Path(directory).expanduser().resolve()
        resolved = (root / filename).resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    if resolved.parent != root:
        return None
    return resolved
