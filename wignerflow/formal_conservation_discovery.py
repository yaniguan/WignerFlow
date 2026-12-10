"""Module alias forwarding `wignerflow.formal_conservation_discovery` to `equitraj`."""

from __future__ import annotations

from equitraj.formal_conservation_discovery import *  # noqa: F401,F403
from equitraj.formal_conservation_discovery import main

if __name__ == "__main__":
    raise SystemExit(main())
