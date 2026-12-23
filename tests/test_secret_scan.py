"""The scan must catch planted fake keys. They are assembled here so the file itself stays clean."""

import importlib.util
from pathlib import Path

import pytest
from detect_secrets.settings import transient_settings

PATH = Path(__file__).parents[1] / "scripts" / "secret_scan.py"
spec = importlib.util.spec_from_file_location("secret_scan", PATH)
secret_scan = importlib.util.module_from_spec(spec)
spec.loader.exec_module(secret_scan)

FAKES = {
    "anthropic": "sk-" + "ant-" + "a1B2" * 8,
    "huggingface": "h" + "f_" + "a1B2" * 8,
    "modal": "a" + "s-" + "a1B2" * 6,
    "aws": "AKI" + "A" + "Q7RS" * 4,
    "github": "gh" + "p_" + "a1B2" * 9,
    "private key": "-----BEGIN RSA " + "PRIVATE KEY-----",
}


@pytest.fixture
def plugins():
    with transient_settings({"plugins_used": [{"name": p} for p in secret_scan.PLUGINS]}):
        yield


@pytest.mark.parametrize("name", FAKES)
def test_planted_fake_is_found(plugins, name: str) -> None:
    assert secret_scan.findings(f'key = "{FAKES[name]}"')


def test_ordinary_text_is_not_flagged(plugins) -> None:
    assert secret_scan.findings("Escalate when C's score is above the 90th percentile.") == []
