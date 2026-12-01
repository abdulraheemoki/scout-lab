"""Sign requests to www.fotmob.com/api the way the FotMob website does.

On 1 Dec 2026 those paths started answering 401 unless the request carried
the x-mas header. The site builds it in its current bundle
(_app-d466354e1175d46d.js): MD5 of the JSON body plus a secret, uppercased,
then the body and signature are base64-encoded. foo, buildTime and the
secret are constants from that bundle. A new site build will change them
and requests will 401 again until these three strings are updated.
"""
import base64
import hashlib
import json
import time
from urllib.parse import urlparse

FOO = "production:209cc7cf6914ff1861d761c688b4e41373288c51"
BUILD_TIME = "1796135052330"
SECRET = "78857cb2c2a2f49ae6a2fdb7e4046c4099caa8e06da4950a30da923a85ac247e"


def needs_signature(url):
    host = urlparse(url).netloc
    return host in ("www.fotmob.com", "fotmob.com") and "/api/" in url


def x_mas(url):
    """Header value for this exact URL. The path and query are what get signed."""
    parsed = urlparse(url)
    path = parsed.path + (("?" + parsed.query) if parsed.query else "")
    body = {
        "url": path,
        "code": int(time.time() * 1000),
        "foo": FOO,
        "buildTime": BUILD_TIME,
    }
    signature = hashlib.md5(
        (json.dumps(body, separators=(",", ":")) + SECRET).encode()
    ).hexdigest().upper()
    raw = json.dumps({"body": body, "signature": signature}, separators=(",", ":"))
    return base64.b64encode(raw.encode()).decode()


def signed_headers(url):
    """Extra headers for one request, or None when the URL is not signed."""
    if not needs_signature(url):
        return None
    return {"x-mas": x_mas(url)}
