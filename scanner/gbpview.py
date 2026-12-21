"""eurview for GBPUSD (report.yml passes no SYM)."""
import os

os.environ["SYM"] = "GBPUSD"
from . import eurview  # noqa: E402

if __name__ == "__main__":
    eurview.SYM = "GBPUSD"
    eurview.main()
