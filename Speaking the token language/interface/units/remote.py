"""Small HTTP client for the classroom queue. Requires no GPU packages."""
from io import BytesIO
import json
import secrets
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import Request, urlopen

from PIL import Image


class Remote:
    def __init__(self, server, timeout):
        self.base = server.rstrip("/")
        url = urlsplit(self.base)
        if url.scheme not in ("http", "https") or not url.netloc or url.query or url.fragment:
            raise ValueError("Use the workshop base URL including http:// or https://.")
        self.student = secrets.token_hex(16)
        self.timeout = timeout

    def request(self, path, body=None, *, binary=False, deadline=None, **query):
        if query:
            path += "?" + urlencode(query)
        req = Request(self.base + path, data=json.dumps(body).encode() if body is not None else None,
                      headers={"Content-Type": "application/json", "Cache-Control": "no-store"})
        deadline = deadline or time.monotonic() + min(self.timeout, 60)
        delay = 0.5
        while time.monotonic() < deadline:
            try:
                with urlopen(req, timeout=max(1, min(30, deadline - time.monotonic()))) as r:
                    data = r.read()
                    return data if binary else json.loads(data)
            except HTTPError as exc:
                if exc.code < 500 and exc.code != 408:
                    try:
                        message = json.loads(exc.read())["detail"]
                    except (ValueError, KeyError):
                        message = f"Workshop returned HTTP {exc.code}"
                    raise RuntimeError(message) from exc
            except (URLError, TimeoutError, ConnectionError, json.JSONDecodeError):
                pass
            time.sleep(delay)
            delay = min(5, delay * 2)
        raise TimeoutError("Workshop unavailable or job still pending. Check the URL and host.")

    def submit(self, **params):
        deadline = time.monotonic() + self.timeout
        payload = dict(student=self.student, request_id=secrets.token_hex(16), **params)
        key = self.request("/jobs", payload, deadline=deadline)["key"]
        while True:
            result = self.request("/jobs/" + quote(key, safe=""), deadline=deadline)
            if "error" in result:
                raise RuntimeError(result["error"])
            if "ahead" not in result:
                return result
            time.sleep(0.75)

    def images(self, model, ids, *, seed=42):
        result = self.submit(kind=model, ids=ids, seed=seed)
        images = []
        for number, (folder, filename) in enumerate(result["images"], seed):
            path = "/images/" + quote(folder, safe="") + "/" + quote(filename, safe="")
            raw = self.request(path, binary=True)
            image = Image.open(BytesIO(raw), formats=["PNG"])
            image.load()
            if json.loads(image.info["ids"]) != ids or image.info["model"] != model:
                raise RuntimeError("The returned image does not match your token sequence.")
            if image.info.get("seed") != str(number):
                raise RuntimeError("The returned image does not match your requested seed.")
            images.append(image)
        return images
