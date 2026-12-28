"""The real entrance rules in the real Caddy, in front of something that repeats
what it was asked for."""

import re
import sys
from collections.abc import Iterable, Iterator
from typing import Any

import pytest
from testcontainers.core.container import DockerContainer
from testcontainers.core.network import Network
from testcontainers.core.wait_strategies import LogMessageWaitStrategy

from tests.conftest import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from check_entrance import CHAT, PRIVATE, ask, problems  # noqa: E402

pytestmark = pytest.mark.integration
BASE = REPO_ROOT / "deploy" / "k8s" / "base"

BEHIND = """
:8000 {
	@chat path /v1/chat/completions
	respond @chat "{method} {uri}" 401
	respond "{method} {uri}"
}
"""
START = 'printf %s "$RULES" > /tmp/rules && caddy run --adapter caddyfile -c /tmp/rules'


def _caddy(network: Network, rules: str, port: int) -> DockerContainer:
    image = re.search(r"image: (caddy:\S+)", (BASE / "entrance.yaml").read_text())
    assert image
    return (
        DockerContainer(image[1])
        .with_network(network)
        .with_env("RULES", rules)
        .with_env("PRISM_ADDRESS", ":8080")
        .with_command(["sh", "-c", START])
        .with_exposed_ports(port)
        # Not for the port: Docker opens that before Caddy listens.
        .waiting_for(LogMessageWaitStrategy("serving initial configuration"))
    )


@pytest.fixture(scope="module")
def entrance() -> Iterator[str]:
    rules = (BASE / "Caddyfile").read_text()
    with (
        Network() as network,
        _caddy(network, BEHIND, 8000).with_network_aliases("prism"),
        _caddy(network, rules, 8080) as front,
    ):
        yield f"http://{front.get_container_host_ip()}:{front.get_exposed_port(8080)}"


def _addresses(routes: Iterable[Any]) -> Iterator[str]:
    for route in routes:
        if included := getattr(route, "original_router", None):
            yield from _addresses(included.routes)
        else:
            yield re.sub(r"{\w+}", "1", route.path)


def _every_address() -> set[str]:
    """All that Prism itself answers, so a new page is refused until it's allowed."""
    from prism.main import app

    return set(_addresses(app.routes)) - {CHAT, "/healthz", "/status"}


def test_only_three_addresses_get_through(entrance: str) -> None:
    addresses = _every_address()
    assert {"/admin/teams", "/admin/dashboard", "/docs", "/metrics"} <= addresses
    assert problems(entrance, sorted({*PRIVATE, *addresses})) == []


@pytest.mark.parametrize("asked", ["/status", "/STATUS", "/%73tatus", "//status"])
def test_prism_only_ever_sees_the_plain_address(entrance: str, asked: str) -> None:
    status, body = ask(entrance, "GET", asked)
    assert (status, body) in [(200, b"GET /status"), (404, b"Not found")]


def test_the_check_notices_an_open_door(entrance: str) -> None:
    # Everything is open on the way in, so it has to complain about each address.
    found = problems(entrance, ["/healthz"])
    assert any(line.startswith("GET /healthz should be refused") for line in found)
