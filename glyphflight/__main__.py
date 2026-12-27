"""Lets `python -m glyphflight` work like the glyphflight command."""
import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
