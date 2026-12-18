"""HTTP test client. No benchmark checkout is required."""

import json

from tests.nano_http import BASE as API
from tests.nano_http import send

BASE = API.removesuffix("/v1")
MODEL = "mistralai/NemoChonk-Nano-95B-A7B-Preview"


def request(path, **body):
    with send(BASE + path, {"model": MODEL, **body} if body else None) as resp:
        return json.load(resp)
