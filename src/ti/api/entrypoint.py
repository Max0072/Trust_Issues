"""Точка входа контейнера: подготовить том TI_DATA_DIR и запустить uvicorn.

Том, смонтированный в /data, на многих платформах принадлежит root, а сервис работает от
пользователя ``ti``. Поэтому:

* контейнер запущен от root → ``chown -R ti:ti`` каталога данных (только то, что принадлежит
  не ti), затем права понижаются до ti (setgroups/setgid/setuid) и запускается uvicorn;
* запущен не от root и каталог недоступен для записи → понятное сообщение в лог и код выхода 78
  (EX_CONFIG), а не падение на первой записи.

Запуск: ``python -m ti.api.entrypoint`` (ENTRYPOINT в Dockerfile).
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
    """Сменить владельца всего, что принадлежит не uid:gid. Возвращает число изменённых путей."""
    changed = 0
    for dirpath, dirnames, filenames in os.walk(root):
        for name in [dirpath, *(os.path.join(dirpath, n) for n in dirnames + filenames)]:
            st = os.lstat(name)
            if st.st_uid != uid or st.st_gid != gid:
                os.lchown(name, uid, gid)
                changed += 1
    return changed


def check_writable(data_dir: Path) -> str | None:
    """None — можно писать; иначе текст причины."""
    try:
        data_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=data_dir, prefix=".ti-write-check-"):
            pass
    except OSError as exc:
        st = data_dir.stat() if data_dir.exists() else None
        owner = f"владелец uid={st.st_uid} gid={st.st_gid}, права {oct(st.st_mode & 0o777)}" if st else "нет каталога"
        return (f"каталог данных {data_dir} недоступен для записи пользователю uid={os.geteuid()} "
                f"({owner}): {exc.strerror or exc}")
    return None


def prepare(data_dir: Path, *, user: str = DEFAULT_USER) -> None:
    """Подготовить каталог данных и (если процесс от root) понизить права до ``user``.
    Не удалось → SystemExit с ненулевым кодом и сообщением в лог."""
    if os.geteuid() == 0:
        try:
            pw = pwd.getpwnam(user)
        except KeyError:
            log.error("пользователь %s не найден в образе: не могу понизить права", user)
            raise SystemExit(EXIT_NOT_WRITABLE) from None
        data_dir.mkdir(parents=True, exist_ok=True)
        n = _chown_tree(data_dir, pw.pw_uid, pw.pw_gid)
        if n:
            log.warning("том %s: владелец изменён на %s у %d путей", data_dir, user, n)
        os.setgroups([])
        os.setgid(pw.pw_gid)
        os.setuid(pw.pw_uid)
        os.environ["HOME"] = pw.pw_dir
        os.environ["USER"] = user
    problem = check_writable(data_dir)
    if problem is not None:
        log.error("%s. Запустите контейнер от root (entrypoint сам сделает chown и понизит права до %s) "
                  "или выдайте права на том пользователю %s.", problem, user, user)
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
