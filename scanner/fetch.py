"""Download Dukascopy history into the cache only (one market). Env: SYMBOL, DAYS."""
import os

from . import dukascopy

if __name__ == "__main__":
    dukascopy.history(os.environ["SYMBOL"], int(os.environ.get("DAYS", "1100")))
