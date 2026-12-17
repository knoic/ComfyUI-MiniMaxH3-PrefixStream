"""Read-only storage-directory configuration for the MiniMax H3 media library.

The library root is changed only by editing ``clip_bin_config.json`` next to
this custom node (or by the ``MINIMAX_CLIP_BIN_DIR`` environment variable).
No HTTP endpoint can change it: the directory is server-side configuration,
owned by whoever can edit the ComfyUI install's files.
"""

import json
import logging
import os
import re
from typing import Optional

logger = logging.getLogger("minimax_clip_bin_storage")

DEFAULT_BIN_DIR_NAME = "minimax_h3_bins"
BIN_ROOT_ENV_VAR = "MINIMAX_CLIP_BIN_DIR"
CONFIG_FILE_NAME = "clip_bin_config.json"
CONFIG_KEY = "clip_bin_dir"

# Editable config file shipped with the plugin (tests may patch this path).
CONFIG_FILE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), CONFIG_FILE_NAME
)


def _import_folder_paths():
    try:
        import folder_paths
        return folder_paths
    except Exception:
        return None


def get_output_base_dir() -> str:
    fp = _import_folder_paths()
    try:
        base = fp.get_output_directory() if fp is not None else None
    except Exception:
        base = None
    return base or "output"


def get_default_bin_dir() -> str:
    """Default library root: ``<ComfyUI output>/minimax_h3_bins``."""
    return os.path.realpath(os.path.join(get_output_base_dir(), DEFAULT_BIN_DIR_NAME))


def _resolve_configured_path(raw: Optional[str]) -> Optional[str]:
    text = "" if raw is None else str(raw).strip().strip('"').strip("'").strip()
    if not text:
        return None
    text = os.path.expanduser(os.path.expandvars(text))
    # A config file may be shared between Windows and Linux machines.  Ignore
    # absolute paths written for the other OS instead of creating a nonsense
    # directory such as \"F:\\x\" under the ComfyUI root on POSIX.
    if os.name == "nt":
        if text.startswith("/") and not text.startswith("//"):
            logger.warning("[Clip Bin] Ignoring POSIX absolute path on Windows: %s", text)
            return None
    else:
        if re.match(r"^[A-Za-z]:[\\/]", text) or text.startswith("\\\\"):
            logger.warning("[Clip Bin] Ignoring Windows absolute path on this platform: %s", text)
            return None
    if not os.path.isabs(text):
        fp = _import_folder_paths()
        base = getattr(fp, "base_path", None) if fp is not None else None
        text = os.path.join(base or os.getcwd(), text)
    return os.path.realpath(text)


_CONFIG_FIELD_RE = re.compile(r'"clip_bin_dir"\s*:\s*"((?:[^"\\]|\\.)*)"', re.DOTALL)


def _raw_config_field(raw_text: str) -> Optional[str]:
    """Extract clip_bin_dir straight from the text, keeping backslashes literal.

    Hand-written Windows paths usually contain single backslashes
    (``"F:\\x\\Media"`` written in the file as ``"F:\\x\\Media"`` with one
    backslash per separator), which strict JSON either rejects or mis-decodes
    (``\\n``, ``\\t``, ``\\b`` ...).  Only ``\\\\`` and ``\\"`` are decoded here;
    every other backslash stays literal so the path survives unchanged.
    """
    match = _CONFIG_FIELD_RE.search(raw_text)
    if not match:
        return None
    token = match.group(1)
    out = []
    index = 0
    while index < len(token):
        char = token[index]
        if char == "\\" and index + 1 < len(token):
            nxt = token[index + 1]
            if nxt in ('"', "\\"):
                out.append(nxt)
            else:
                out.append("\\")
                out.append(nxt)
            index += 2
        else:
            out.append(char)
            index += 1
    return "".join(out)


def read_config_bin_dir() -> Optional[str]:
    """Return the configured directory from the JSON file, or None.

    Strict JSON is preferred.  For hand-edited Windows paths with single
    backslashes, the clip_bin_dir field is recovered from the raw text so that
    ``"F:\\x\\Media"`` works without double-escaping.
    """
    try:
        with open(CONFIG_FILE_PATH, "r", encoding="utf-8-sig") as stream:
            raw_text = stream.read()
    except FileNotFoundError:
        return None
    except OSError as exc:
        logger.warning("[Clip Bin] Ignoring unreadable config %s: %s", CONFIG_FILE_PATH, exc)
        return None

    strict_error = None
    data = None
    try:
        data = json.loads(raw_text)
    except ValueError as exc:
        strict_error = exc

    value = None
    if isinstance(data, dict):
        candidate = data.get(CONFIG_KEY)
        if isinstance(candidate, str):
            value = candidate
    elif data is not None:
        strict_error = ValueError("expected a JSON object")
        logger.warning("[Clip Bin] Config %s is not a JSON object; falling back to raw field parsing", CONFIG_FILE_PATH)

    # A path with single-backslash \n / \t / \b etc. is valid JSON but decodes
    # into control characters, which no real directory name contains.
    misdecoded = value is not None and isinstance(value, str) and any(ord(c) < 32 for c in value)
    if value is None or misdecoded:
        raw_value = _raw_config_field(raw_text)
        if raw_value is not None and raw_value.strip():
            logger.warning(
                "[Clip Bin] Config %s is not strict JSON (%s); recovered clip_bin_dir from the raw field. "
                "Forward slashes (F:/x/Media) are recommended.",
                CONFIG_FILE_PATH, strict_error if strict_error is not None else "control characters in path",
            )
            value = raw_value
        elif strict_error is not None:
            logger.warning(
                "[Clip Bin] Ignoring invalid JSON in %s: %s. "
                "If clip_bin_dir contains a Windows path, forward slashes (F:/x/Media) "
                "or double backslashes (F:\\\\x\\\\Media) are recommended.",
                CONFIG_FILE_PATH, strict_error,
            )
            return None

    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()


def get_configured_bin_root() -> Optional[str]:
    """Effective override: environment variable first, then the config file."""
    env_root = _resolve_configured_path(os.environ.get(BIN_ROOT_ENV_VAR))
    if env_root:
        return env_root
    return _resolve_configured_path(read_config_bin_dir())


def get_bin_root(ensure: bool = True) -> str:
    """Current library root (configured override or default)."""
    root = get_configured_bin_root() or get_default_bin_dir()
    if ensure:
        os.makedirs(root, exist_ok=True)
    return root
