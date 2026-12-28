"""Desktop launcher: starts the Streamlit server, shows it in a native window, stops the server when the window closes.

    python desktop.py
"""
import atexit
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import webview

ROOT = Path(__file__).resolve().parent


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()


def main():
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"), "--server.headless=true",
         f"--server.port={port}", "--server.address=127.0.0.1", "--browser.gatherUsageStats=false"],
        cwd=ROOT)
    atexit.register(stop, proc)
    try:
        for _ in range(240):
            try:
                urllib.request.urlopen(f"{url}/_stcore/health", timeout=1)
                break
            except OSError:
                if proc.poll() is not None:
                    sys.exit("Streamlit failed to start.")
                time.sleep(0.5)
        webview.settings["ALLOW_DOWNLOADS"] = True
        window = webview.create_window("Inkprint", url, width=1280, height=900)
        # DESKTOP_SMOKE=1: open, wait for the page, close — used to test start/stop.
        webview.start((lambda: (time.sleep(3), window.destroy())) if os.environ.get("DESKTOP_SMOKE") else None)
    finally:
        stop(proc)


if __name__ == "__main__":
    main()
