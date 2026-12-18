"""Loopback HTTP test client. No benchmark checkout is required."""

import json
import urllib.request

BASE = "http://127.0.0.1:18765"
MODEL = "mistralai/NemoChonk-Nano-95B-A7B-Preview"


def request(path, **body):
    req = urllib.request.Request(
        BASE + path,
        json.dumps({"model": MODEL, **body}).encode() if body else None,
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.load(resp)
