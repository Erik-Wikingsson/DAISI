import os
from pathlib import Path
from typing import Optional


_ENV_LOADED = False


def _find_dotenv() -> Optional[Path]:
    cwd = Path.cwd().resolve()
    for base in (cwd, *cwd.parents):
        candidate = base / ".env"
        if candidate.is_file():
            return candidate

    repo_candidate = Path(__file__).resolve().parent / ".env"
    if repo_candidate.is_file():
        return repo_candidate

    return None


def load_env_file() -> None:
    global _ENV_LOADED
    if _ENV_LOADED:
        return

    env_path = _find_dotenv()
    if env_path is None:
        _ENV_LOADED = True
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")

        if key:
            os.environ.setdefault(key, value)

    _ENV_LOADED = True


def get_env(name: str, default: Optional[str] = None) -> Optional[str]:
    load_env_file()
    return os.environ.get(name, default)
