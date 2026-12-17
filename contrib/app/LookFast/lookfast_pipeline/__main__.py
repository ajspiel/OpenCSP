"""Entry point: ``python -m contrib.app.LookFast.lookfast_pipeline <command> ...`` (see cli.py)."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
