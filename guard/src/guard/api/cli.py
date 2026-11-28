"""Команда `guard serve`: uvicorn guard.api:app на $PORT (по умолчанию 8080)."""

from __future__ import annotations

import argparse
import logging
import os


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="guard")
    sub = parser.add_subparsers(dest="cmd", required=True)
    serve = sub.add_parser("serve", help="запустить HTTP API guard")
    serve.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"))
    serve.add_argument("--port", type=int, default=int(os.environ.get("PORT", "") or 8080))
    args = parser.parse_args(argv)

    if args.cmd == "serve":
        import uvicorn

        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        uvicorn.run("guard.api:app", host=args.host, port=args.port, proxy_headers=True)


if __name__ == "__main__":
    main()
