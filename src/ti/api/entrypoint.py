"""Container entry point: prepare the TI_DATA_DIR volume and start uvicorn.

On many platforms the volume mounted at /data is owned by root, while the service runs as
user ``ti``. Therefore:

* container started as root → ``chown -R ti:ti`` of the data directory (only what is not owned
  by ti), then privileges are dropped to ti (setgroups/setgid/setuid) and uvicorn is started;
* started as non-root and the directory is not writable → a clear log message and exit code 78
  (EX_CONFIG), instead of crashing on the first write.

Run: ``python -m ti.api.entrypoint`` (ENTRYPOINT in the Dockerfile).
"""

from __future__ import annotations

import logging
import os
import pwd
import sys
import tempfile
from pathlib import Path

from ti.contracts import paths

log = logging.getLogger("ti.entrypoint")

RUN_AS_ENV = "TI_RUN_AS"
DEFAULT_USER = "ti"
EXIT_NOT_WRITABLE = 78


def _chown_tree(root: Path, uid: int, gid: int) -> int:
    """Change the owner of everything not owned by uid:gid. Returns the number of paths changed."""
    changed = 0
    for dirpath, dirnames, filenames in os.walk(root):
        for name in [dirpath, *(os.path.join(dirpath, n) for n in dirnames + filenames)]:
            st = os.lstat(name)
            if st.st_uid != uid or st.st_gid != gid:
                os.lchown(name, uid, gid)
                changed += 1
    return changed


def check_writable(data_dir: Path) -> str | None:
    """None if writable; otherwise the reason text."""
    try:
        data_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=data_dir, prefix=".ti-write-check-"):
            pass
    except OSError as exc:
        st = data_dir.stat() if data_dir.exists() else None
        owner = f"owner uid={st.st_uid} gid={st.st_gid}, mode {oct(st.st_mode & 0o777)}" if st else "no directory"
        return (f"data directory {data_dir} is not writable by user uid={os.geteuid()} "
                f"({owner}): {exc.strerror or exc}")
    return None


def prepare(data_dir: Path, *, user: str = DEFAULT_USER) -> None:
    """Prepare the data directory and (if the process runs as root) drop privileges to ``user``.
    On failure → SystemExit with a non-zero code and a log message."""
    if os.geteuid() == 0:
        try:
            pw = pwd.getpwnam(user)
        except KeyError:
            log.error("user %s not found in the image: cannot drop privileges", user)
            raise SystemExit(EXIT_NOT_WRITABLE) from None
        data_dir.mkdir(parents=True, exist_ok=True)
        n = _chown_tree(data_dir, pw.pw_uid, pw.pw_gid)
        if n:
            log.warning("volume %s: owner changed to %s on %d paths", data_dir, user, n)
        os.setgroups([])
        os.setgid(pw.pw_gid)
        os.setuid(pw.pw_uid)
        os.environ["HOME"] = pw.pw_dir
        os.environ["USER"] = user
    problem = check_writable(data_dir)
    if problem is not None:
        log.error("%s. Run the container as root (the entrypoint will chown and drop privileges to %s itself) "
                  "or grant user %s access to the volume.", problem, user, user)
        raise SystemExit(EXIT_NOT_WRITABLE)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    data_dir = paths.data_dir()
    prepare(data_dir, user=os.environ.get(RUN_AS_ENV, DEFAULT_USER))
    port = os.environ.get("PORT", "8000")
    args = ["uvicorn", "ti.api:app", "--host", "0.0.0.0", "--port", port, *sys.argv[1:]]
    os.execvp(args[0], args)


if __name__ == "__main__":  # pragma: no cover
    main()
