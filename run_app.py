"""Launch the Streamlit dashboard - just press Run on this file in PyCharm."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    cmd = [sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"), "--server.headless", "false"]
    print("Starting dashboard ->", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT)
