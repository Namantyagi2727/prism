"""The alert rules, checked by Prometheus' own test tool."""

import re

import pytest
from testcontainers.core.container import DockerContainer

from tests.conftest import REPO_ROOT

pytestmark = pytest.mark.integration
FOLDER = REPO_ROOT / "deploy" / "k8s"


def test_alerts_go_off_when_they_should() -> None:
    manifest = (FOLDER / "base" / "prometheus.yaml").read_text()
    image = re.search(r"image: (prom/prometheus:\S+)", manifest)
    assert image
    with (
        DockerContainer(image[1])
        .with_volume_mapping(str(FOLDER), "/rules", "ro")
        .with_kwargs(entrypoint="sleep")
        .with_command("60") as prometheus
    ):
        for check in (
            "test rules /rules/alerts_test.yml",
            "check config /rules/base/prometheus.yml",
        ):
            code, output = prometheus.exec(f"promtool {check}")
            assert code == 0, output.decode()


def test_every_number_in_the_rules_is_one_prism_reports() -> None:
    from prometheus_client import REGISTRY, generate_latest

    import prism.main  # noqa: F401 - registers them

    rules = (FOLDER / "base" / "alerts.yml").read_text()
    reported = generate_latest(REGISTRY).decode()
    names = set(re.findall(r"\bprism_\w+", rules))
    assert len(names) == 3
    assert all(f"# TYPE {name}" in reported for name in names)
