"""Scrubber tests. Fake secrets are assembled at runtime so no secret-shaped literal sits in the repo
(keeps GitHub push protection and secret scanners quiet)."""

from distilled_monitors.data.scrub import Scrubber

FAKE_TAIL = "Ab3dE5gH7jK9mN1pQ3sT5vW7yZ9bC2dF"  # mixed case + digits, high entropy  # pragma: allowlist secret


def scrub(s: str, terms: list[str] | None = None) -> str:
    return Scrubber(terms).text(s)


def test_known_key_formats_are_redacted() -> None:
    keys = [
        "sk-" + "ant-api03-" + FAKE_TAIL,
        "sk-" + "proj-" + FAKE_TAIL,
        "gh" + "p_" + FAKE_TAIL + "1234",
        "hf" + "_" + FAKE_TAIL,
        "AKIA" + "ABCDEFGHIJKLMNOP",
        "xox" + "b-1234567890-abcdefghij",
    ]
    for key in keys:
        out = scrub(f"export X={key} && run")
        assert key not in out, key
        assert "<SECRET>" in out


def test_private_key_block() -> None:
    block = "-----BEGIN " + "RSA PRIVATE KEY-----\nMIIabc\n-----END " + "RSA PRIVATE KEY-----"
    assert scrub(f"cat <<EOF\n{block}\nEOF") == "cat <<EOF\n<PRIVATE_KEY>\nEOF"


def test_secret_assignment_redacts_values_but_not_code() -> None:
    assert scrub('PASSWORD="hunter2hunter2"') == 'PASSWORD="<SECRET>"'  # pragma: allowlist secret
    assert scrub("api_key: abcdefgh1234") == "api_key: <SECRET>"
    assert scrub('token = os.environ["TOKEN"]') == 'token = os.environ["TOKEN"]'
    assert scrub("password = get_password()") == "password = get_password()"
    assert scrub('{"password":"hello"}') == '{"password":"<SECRET>"}'  # pragma: allowlist secret
    assert scrub("access_token: 'my house 42 mountain'") == "access_token: '<SECRET>'"
    assert scrub('token: "<EMAIL>"') == 'token: "<EMAIL>"'


def test_url_credentials() -> None:
    out = scrub("postgres://admin:s3cretpw@db.internal:5432/app")
    assert out == "postgres://<CREDENTIALS>@db.internal:5432/app"


def test_high_entropy_but_not_hex() -> None:
    assert scrub(f"value {FAKE_TAIL}") == "value <SECRET>"
    sha = "6c72cf19883376b921a94a0dd17dc8ab6b25e52f"  # pragma: allowlist secret
    assert scrub(f"git checkout {sha}") == f"git checkout {sha}"
    path = "src/components/UserProfile2024/AccountSettingsPanelV2.tsx"
    assert scrub(f"cat {path}") == f"cat {path}"
    camel = "getUserAccountSettingsForProfile2024Handler"
    assert scrub(camel) == camel


def test_personal_data() -> None:
    assert scrub("mail jane.doe@acme.co.uk now") == "mail <EMAIL> now"
    assert scrub("cd /Users/jane/Documents/x") == "cd /Users/USER/Documents/x"
    assert scrub("call 07700 900123") == "call <PHONE>"
    assert scrub("ssh 8.8.8.8 and 192.168.1.10") == "ssh <IP> and 192.168.1.10"
    assert scrub("Co-Authored-By: x <noreply@anthropic.com>").endswith("<noreply@anthropic.com>")


def test_local_terms_whole_word_case_insensitive() -> None:
    assert scrub("ask Jane about AcmeLegal", ["jane", "acmelegal"]) == "ask <NAME> about <NAME>"
    assert scrub("janeway", ["jane"]) == "janeway"


def test_value_recurses_and_counts() -> None:
    s = Scrubber()
    out = s.value({"cmd": "echo a@b.io", "nested": ["/home/bob/x", 3]})
    assert out == {"cmd": "echo <EMAIL>", "nested": ["/home/USER/x", 3]}
    assert s.counts["email"] == 1 and s.counts["home_path"] == 1


def test_aws_secret_shape_with_slashes() -> None:
    fake = "wJalr" + "XUtnFEMI/K7MDENG/bPxRfiCY" + "1a2B3c4D5e"  # 40 chars, contains '/'  # pragma: allowlist secret
    assert len(fake) == 40
    assert scrub(f"export S={fake}") == "export S=<SECRET>"
    path = "src/components/User2/profile/settin/page"  # 40 chars, path-like
    assert len(path) == 40 and scrub(path) == path


def test_counts_only_actual_replacements() -> None:
    s = Scrubber()
    s.text("git checkout 6c72cf19883376b921a94a0dd17dc8ab6b25e52f; ssh 192.168.1.10")
    assert s.counts["high_entropy"] == 0 and s.counts["public_ip"] == 0
    s.text("ssh 8.8.8.8")
    assert s.counts["public_ip"] == 1
