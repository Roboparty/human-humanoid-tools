"""Platform-aware cache and config paths for hhtools."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from platformdirs import user_cache_dir, user_config_dir, user_data_dir

HHTOOLS_CACHE_ENV = "HHTOOLS_CACHE_DIR"
HHTOOLS_ROBOT_DIR_ENV = "HHTOOLS_ROBOT_DIR"
HHTOOLS_BUNDLED_ROBOT_PATH_ENV = "HHTOOLS_BUNDLED_ROBOT_PATH"
HHTOOLS_BUNDLED_MOTION_PATH_ENV = "HHTOOLS_BUNDLED_MOTION_PATH"
HHTOOLS_JOB_HISTORY_DIR_ENV = "HHTOOLS_JOB_HISTORY_DIR"
HHTOOLS_WEB_SETTINGS_PATH_ENV = "HHTOOLS_WEB_SETTINGS_PATH"
HHTOOLS_MOTION_LIBRARY_ROOT_ENV = "HHTOOLS_MOTION_LIBRARY_ROOT"
HHTOOLS_MOTION_LIBRARY_SETTINGS_PATH_ENV = "HHTOOLS_MOTION_LIBRARY_SETTINGS_PATH"


def _norm_path_for_compare(path: Path) -> Path:
    resolved = path.expanduser().resolve(strict=False)
    if sys.platform in {"darwin", "win32"}:
        return Path(str(resolved).lower())
    return resolved


def is_inside_app_bundle_resources(path: str | Path) -> bool:
    """Return True when ``path`` resides under a macOS ``*.app/Contents/Resources`` bundle."""
    raw = Path(path).expanduser()
    for candidate in (raw, raw.resolve(strict=False)):
        parts = tuple(part.lower() for part in candidate.parts)
        for idx in range(len(parts) - 2):
            if (
                parts[idx].endswith(".app")
                and parts[idx + 1] == "contents"
                and parts[idx + 2] == "resources"
            ):
                return True
    return False


def _configured_bundle_roots(env_var: str) -> tuple[Path, ...]:
    raw = os.environ.get(env_var, "")
    roots: list[Path] = []
    for part in raw.split(os.pathsep):
        cleaned = part.strip()
        if not cleaned:
            continue
        roots.append(_norm_path_for_compare(Path(cleaned)))
    if env_var == HHTOOLS_BUNDLED_MOTION_PATH_ENV:
        # Packaged desktop builds place bundled motions beside bundled robots
        # under ``builtin/motions``; recognize that sibling even if only
        # ``HHTOOLS_BUNDLED_ROBOT_PATH`` was forwarded.
        for part in os.environ.get(HHTOOLS_BUNDLED_ROBOT_PATH_ENV, "").split(os.pathsep):
            cleaned = part.strip()
            if not cleaned:
                continue
            robot_root = Path(cleaned).expanduser().resolve(strict=False)
            if robot_root.name.lower() == "robots":
                roots.append(_norm_path_for_compare(robot_root.parent / "motions"))
    return tuple(roots)


def is_bundled_asset_path(
    *paths: str | Path | None,
    env_var: str | None = None,
) -> bool:
    """Return True if any path lies inside packaged read-only app resources.

    Protects signed desktop bundles (``*.app/Contents/Resources/...``) and
    configured bundled asset roots (``HHTOOLS_BUNDLED_ROBOT_PATH`` /
    ``HHTOOLS_BUNDLED_MOTION_PATH``) from accidental in-place writes even when
    the installation directory happens to be user-writable.
    """
    roots = _configured_bundle_roots(env_var) if env_var else ()
    for item in paths:
        if item is None:
            continue
        if is_inside_app_bundle_resources(item):
            return True
        resolved = _norm_path_for_compare(Path(item))
        for root in roots:
            if resolved.is_relative_to(root):
                return True
    return False


def hhtools_cache_dir() -> Path:
    """Return (and create) the hhtools per-user cache directory.

    Honours the ``HHTOOLS_CACHE_DIR`` environment variable when set; otherwise falls back to the
    platform-standard user cache directory (``~/.cache/hhtools`` on Linux, ``%LOCALAPPDATA%``
    on Windows, ``~/Library/Caches/hhtools`` on macOS).
    """
    override = os.environ.get(HHTOOLS_CACHE_ENV)
    p = Path(override) if override else Path(user_cache_dir("hhtools", "hhtools"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def user_robot_dir() -> Path:
    """Return (and create) the per-user robot preset library.

    Web UI uploads and ``hhtools robot add``-style user installs land here so
    they survive server restarts.  Honours ``HHTOOLS_ROBOT_DIR`` when set;
    otherwise ``$XDG_CONFIG_HOME/hhtools/robots`` (typically
    ``~/.config/hhtools/robots`` on Linux).
    """
    override = os.environ.get(HHTOOLS_ROBOT_DIR_ENV)
    if override:
        p = Path(override).expanduser()
    else:
        xdg = os.environ.get("XDG_CONFIG_HOME")
        user_cfg = Path(xdg).expanduser() if xdg else Path.home() / ".config"
        p = user_cfg / "hhtools" / "robots"
    p.mkdir(parents=True, exist_ok=True)
    return p


def user_calibration_overlay_dir(
    robot_component: str,
    *,
    user_root: str | Path | None = None,
) -> Path:
    """Return a separate mutable layer beside the registered robot bundles.

    Callers supply their validated/encoded robot directory component. Overlay
    directories may not be symlinks: even a link within the library could point
    back into a registered bundle and invalidate its content identity on save.
    This read-only helper does not create the layer.
    """

    if (
        not robot_component
        or robot_component in {".", ".."}
        or any(character in robot_component for character in "/\\:")
    ):
        raise ValueError("unsafe calibration robot directory")
    root = (Path(user_root).expanduser() if user_root is not None else user_robot_dir()).resolve(
        strict=False
    )
    overlays = root / ".calibration-overlays"
    directory = overlays / robot_component
    if overlays.is_symlink() or directory.is_symlink():
        raise ValueError("calibration overlay directories must not be symlinks")
    return directory


def user_job_history_dir() -> Path:
    """Return the persistent per-user Web job-history directory.

    Job records are application data rather than an ephemeral compute cache. Tests and
    portable installations can redirect the directory with ``HHTOOLS_JOB_HISTORY_DIR``;
    ``XDG_STATE_HOME`` and ``XDG_CONFIG_HOME`` are also honoured before the platform
    default so isolated environments never write into the real user profile.
    """
    override = os.environ.get(HHTOOLS_JOB_HISTORY_DIR_ENV)
    if override:
        p = Path(override).expanduser()
    else:
        xdg = os.environ.get("XDG_STATE_HOME") or os.environ.get("XDG_CONFIG_HOME")
        p = (
            Path(xdg).expanduser() / "hhtools" / "jobs"
            if xdg
            else Path(user_data_dir("hhtools", "hhtools")) / "jobs"
        )
    p.mkdir(parents=True, exist_ok=True)
    return p


def user_web_settings_path() -> Path:
    """Return the cross-platform file used for persistent Web service settings."""

    override = os.environ.get(HHTOOLS_WEB_SETTINGS_PATH_ENV)
    if override:
        return Path(override).expanduser()
    return Path(user_config_dir("hhtools", "hhtools")) / "web-settings.json"


def user_motion_library_root() -> Path:
    """Return the configured or platform-standard Motion Library directory.

    ``HHTOOLS_MOTION_LIBRARY_ROOT`` is an explicit process-level override.  An
    XDG configuration root keeps existing Linux deployments and isolated test
    environments on their historical ``$XDG_CONFIG_HOME/hhtools/motions``
    path.  On hosts without XDG, an already populated legacy
    ``~/.config/hhtools/motions`` directory wins so an upgrade never makes an
    existing library appear to vanish.  New installations use the platform
    data directory (LocalAppData on Windows, Application Support on macOS, and
    the XDG data directory on Linux).

    The directory is not created here.  Callers choosing a managed storage
    root must validate/adopt it before performing writes.
    """

    override = os.environ.get(HHTOOLS_MOTION_LIBRARY_ROOT_ENV)
    if override:
        return Path(override).expanduser()

    xdg_config = os.environ.get("XDG_CONFIG_HOME")
    if xdg_config:
        return Path(xdg_config).expanduser() / "hhtools" / "motions"

    legacy = Path.home() / ".config" / "hhtools" / "motions"
    if legacy.exists():
        return legacy
    return Path(user_data_dir("hhtools", "hhtools")) / "motions"


def user_motion_library_settings_path() -> Path:
    """Return the JSON file used for the persistent Motion Library setting."""

    override = os.environ.get(HHTOOLS_MOTION_LIBRARY_SETTINGS_PATH_ENV)
    if override:
        return Path(override).expanduser()
    xdg_config = os.environ.get("XDG_CONFIG_HOME")
    if xdg_config:
        return Path(xdg_config).expanduser() / "hhtools" / "motion-library-settings.json"
    return Path(user_config_dir("hhtools", "hhtools")) / "motion-library-settings.json"


__all__ = [
    "HHTOOLS_BUNDLED_MOTION_PATH_ENV",
    "HHTOOLS_BUNDLED_ROBOT_PATH_ENV",
    "HHTOOLS_CACHE_ENV",
    "HHTOOLS_JOB_HISTORY_DIR_ENV",
    "HHTOOLS_MOTION_LIBRARY_ROOT_ENV",
    "HHTOOLS_MOTION_LIBRARY_SETTINGS_PATH_ENV",
    "HHTOOLS_ROBOT_DIR_ENV",
    "HHTOOLS_WEB_SETTINGS_PATH_ENV",
    "hhtools_cache_dir",
    "is_bundled_asset_path",
    "is_inside_app_bundle_resources",
    "user_calibration_overlay_dir",
    "user_job_history_dir",
    "user_motion_library_root",
    "user_motion_library_settings_path",
    "user_robot_dir",
    "user_web_settings_path",
]
