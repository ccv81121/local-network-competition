"""Run every tutorial script in a subprocess and print one line per tutorial.

usage: python tutorials/run_all.py
Exit code 1 if any tutorial fails.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
scripts = sorted(HERE.glob("[0-9][0-9]_*.py"))
failed = []
for script in scripts:
    start = time.time()
    done = subprocess.run([sys.executable, "-I", str(script)], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    status = "pass" if done.returncode == 0 else "FAIL"
    print(f"{script.name:<46s} {status}  {time.time() - start:5.1f} s")
    if done.returncode:
        failed.append(script.name)
        print(done.stdout[-1500:], done.stderr[-1500:], sep="\n")
print(f"{len(scripts) - len(failed)} of {len(scripts)} tutorials passed")
sys.exit(1 if failed else 0)
