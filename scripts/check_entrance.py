"""Check from outside what an entrance lets through.

    python scripts/check_entrance.py https://prism.example.com

Only the chat address, the health check and the status page may answer. Needs no key
and nothing but Python. It ends with an error if anything else gets through.
"""

import sys
from collections.abc import Iterable, Iterator, Mapping
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from urllib.parse import urlsplit

CHAT = "/v1/chat/completions"
OPEN = {("GET", "/healthz"), ("GET", "/status"), ("POST", CHAT)}
OPEN |= {("HEAD", path) for method, path in OPEN if method == "GET"}

# The entrance's own words. Anything Prism refuses by itself looks different.
REFUSED = (404, b"Not found")
TOO_BIG = 413

PRIVATE = [
    "/",
    "/admin",
    "/admin/",
    "/admin/dashboard",
    "/admin/keys",
    "/admin/providers",
    "/admin/teams",
    "/docs",
    "/docs/oauth2-redirect",
    "/openapi.json",
    "/redoc",
    "/metrics",
    "/metrics/",
    "/readyz",
    "/v1/models",
    # Not Prism's own, but what people try on Prometheus and others.
    "/.env",
    "/-/healthy",
    "/api/v1/query?query=up",
    "/graph",
]


def _spellings(path: str) -> Iterator[str]:
    """Other ways to write an address, some of which fool a careless filter."""
    yield path
    yield path.upper()
    yield "/" + path
    yield "/." + path
    yield path + "?x=/status"
    yield path + "#/status"
    yield f"/%{ord(path[1]):02x}{path[2:]}" if len(path) > 1 else "/%2f"
    for open_path in ("/status", "/healthz", CHAT):
        yield f"{open_path}/..{path}"
        yield f"{open_path}/%2e%2e{path}"
        yield f"{open_path}%2f..{path}"
        yield f"{open_path};{path}"
        yield f"{open_path}{path}"


def ask(
    address: str,
    method: str,
    path: str,
    body: bytes | None = None,
    headers: Mapping[str, str] | None = None,
) -> tuple[int, bytes]:
    """Send the path exactly as it is. Most HTTP libraries would tidy it up."""
    url = urlsplit(address)
    make = HTTPSConnection if url.scheme == "https" else HTTPConnection
    connection = make(url.hostname or "", url.port, timeout=20)
    try:
        connection.request(method, path, body, headers or {})
        reply = connection.getresponse()
        return reply.status, reply.read()
    finally:
        connection.close()


def problems(address: str, private: Iterable[str] = PRIVATE) -> list[str]:
    """What's wrong with the entrance at this address. Empty means nothing is."""
    found = []

    def expect(what: str, got: tuple[int, bytes], fine: bool) -> None:
        if not fine:
            found.append(f"{what}: got {got[0]} {got[1][:80]!r}")

    got = ask(address, "GET", "/healthz")
    expect("the health check should answer", got, got[0] == 200)
    got = ask(address, "GET", "/status")
    expect("the status page should answer", got, got[0] in (200, 503))
    got = ask(address, "POST", CHAT, b"{}")
    expect("a chat without a key should be refused by Prism", got, got[0] == 401)

    # Only announced. The entrance refuses it before any of it is sent.
    got = ask(address, "POST", CHAT, headers={"Content-Length": "3000000"})
    expect("a request of 3 MB should be refused", got, got[0] == TOO_BIG)

    for path in private:
        for spelling in _spellings(path):
            for method in ("GET", "POST"):
                got = ask(address, method, spelling)
                expect(f"{method} {spelling} should be refused", got, got == REFUSED)
    for path in ("/healthz", "/status", CHAT):
        for method in ("GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "TRACE"):
            if (method, path) not in OPEN:
                got = ask(address, method, path)
                expect(f"{method} {path} should be refused", got, got == REFUSED)
    return found


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        found = problems(sys.argv[1])
    except (OSError, HTTPException) as exc:
        print(f"Couldn't finish: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    for problem in found:
        print(problem)
    if not found:
        print("Only the chat address, the health check and the status page answer.")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
