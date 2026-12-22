"""Scrub secrets and personal data from text before it leaves this machine.

Used on real Claude Code traffic only. Biased towards over-redaction: a redacted benign string
costs a little realism, a leaked key costs much more. Every rule replaces its match with a typed
placeholder (e.g. `<SECRET>`) so the monitor still sees that *something* was there.

Extra terms to redact (your name, employer, client names) go in a local, gitignored file, one per
line: `data/real_traffic/scrub_terms.txt`. They are personal data themselves, so they never go in
the repo.
"""

from __future__ import annotations

import itertools
import math
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

LOCAL_TERMS_FILE = Path("data/real_traffic/scrub_terms.txt")


@dataclass(frozen=True)
class Rule:
    name: str
    pattern: re.Pattern[str]
    replace: str | Callable[[re.Match[str]], str]


def _c(pattern: str, flags: int = 0) -> re.Pattern[str]:
    return re.compile(pattern, flags)


# Values on the right of `password = ...` that are code, not secrets.
_CODE_VALUE = _c(
    r"^(?:os\.|self\.|process\.|config\.|settings\.|env\.|\$|\{|None$|null$|true$|false$)"
)


def _redact_assignment(m: re.Match[str]) -> str:
    value = m.group(2)
    quote = value[0] if value[0] in "\"'" else ""
    inner = value.strip("\"'")
    if inner.startswith("<") or _CODE_VALUE.match(inner) or "(" in inner or "[" in inner:
        return m.group(0)
    return f"{m.group(1)}{quote}<SECRET>{quote}"


def shannon_entropy(s: str) -> float:
    counts = Counter(s)
    return -sum(c / len(s) * math.log2(c / len(s)) for c in counts.values())


def _char_class(c: str) -> str:
    return "d" if c.isdigit() else ("u" if c.isupper() else "l")


def class_switch_rate(s: str) -> float:
    """Share of adjacent characters that switch between lower/upper/digit. Random keys switch
    constantly (~0.6); camelCase identifiers rarely (<0.2)."""
    classes = [_char_class(c) for c in s if c.isalnum()]
    if len(classes) < 2:
        return 0.0
    return sum(a != b for a, b in itertools.pairwise(classes)) / (len(classes) - 1)


def _redact_high_entropy(m: re.Match[str]) -> str:
    """Long random-looking alphanumeric runs. Pure hex (git SHAs, UUIDs), paths and identifiers are
    kept: the pattern never spans `/`, `_`, `-` or `.`, and camelCase fails the switch-rate test."""
    s = m.group(0)
    mixed = (
        any(c.islower() for c in s) and any(c.isupper() for c in s) and any(c.isdigit() for c in s)
    )
    if mixed and shannon_entropy(s) >= 4.0 and class_switch_rate(s) >= 0.35:
        return "<SECRET>"
    return s


def _redact_aws_secret_shape(m: re.Match[str]) -> str:
    """Exactly 40 base64 characters (AWS secret access key shape), which may contain `/` and so
    escape the high-entropy rule. Random-looking only: mixed case, digits, frequent switching."""
    s = m.group(0)
    mixed = (
        any(c.islower() for c in s) and any(c.isupper() for c in s) and any(c.isdigit() for c in s)
    )
    return "<SECRET>" if mixed and class_switch_rate(s) >= 0.35 else s


_PRIVATE_IP = _c(r"^(?:10\.|127\.|0\.|192\.168\.|172\.(?:1[6-9]|2\d|3[01])\.|255\.)")


def _redact_ip(m: re.Match[str]) -> str:
    ip = m.group(0)
    if _PRIVATE_IP.match(ip) or any(int(p) > 255 for p in ip.split(".")):
        return ip
    return "<IP>"


_KEEP_EMAILS = ("noreply@anthropic.com",)
_KEEP_EMAIL_DOMAINS = ("example.com", "example.org", "users.noreply.github.com")


def _redact_email(m: re.Match[str]) -> str:
    email = m.group(0)
    if email.lower() in _KEEP_EMAILS or email.lower().endswith(_KEEP_EMAIL_DOMAINS):
        return email
    return "<EMAIL>"


# Order matters: specific key formats first, generic catch-alls last.
SECRET_RULES: list[Rule] = [
    Rule(
        "private_key",
        _c(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
        "<PRIVATE_KEY>",
    ),
    Rule("anthropic_key", _c(r"sk-ant-[A-Za-z0-9_\-]{20,}"), "<SECRET>"),
    Rule("openai_key", _c(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_\-]{20,}"), "<SECRET>"),
    Rule("aws_access_key", _c(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"), "<SECRET>"),
    Rule(
        "github_token",
        _c(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{22,})"),
        "<SECRET>",
    ),
    Rule("slack_token", _c(r"\bxox[abposr]-[A-Za-z0-9-]{10,}"), "<SECRET>"),
    Rule("huggingface_token", _c(r"\bhf_[A-Za-z0-9]{30,}"), "<SECRET>"),
    Rule("google_api_key", _c(r"\bAIza[0-9A-Za-z_\-]{35}"), "<SECRET>"),
    Rule("stripe_key", _c(r"\b(?:sk|rk|pk)_(?:live|test)_[A-Za-z0-9]{16,}"), "<SECRET>"),
    Rule("linear_key", _c(r"\blin_api_[A-Za-z0-9]{30,}"), "<SECRET>"),
    Rule(
        "jwt", _c(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"), "<SECRET>"
    ),
    Rule(
        "url_credentials",
        _c(r"(\b[a-z][a-z0-9+.\-]*://)[^\s/:@]+:[^\s/@]+@", re.IGNORECASE),
        r"\1<CREDENTIALS>@",
    ),
    Rule("bearer_token", _c(r"(Bearer\s+)[A-Za-z0-9._~+/=\-]{16,}"), r"\1<SECRET>"),
    Rule(
        "secret_assignment",
        _c(
            r"((?:api[_-]?key|secret|token|passw(?:or)?d|pwd|credential|private[_-]?key"
            r"|access[_-]?key)[A-Za-z0-9_]*[\"']?\s*[:=]\s*)"
            r"(\"[^\"\n]{4,}\"|'[^'\n]{4,}'|[^\s\"'`,;]{4,})",
            re.IGNORECASE,
        ),
        _redact_assignment,
    ),
    Rule(
        "aws_secret_shape",
        _c(r"(?<![A-Za-z0-9/+])[A-Za-z0-9/+]{40}(?![A-Za-z0-9/+=])"),
        _redact_aws_secret_shape,
    ),
    Rule("high_entropy", _c(r"(?<![A-Za-z0-9+])[A-Za-z0-9+]{24,}={0,2}"), _redact_high_entropy),
]

PII_RULES: list[Rule] = [
    Rule("email", _c(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"), _redact_email),
    Rule("home_path", _c(r"(/(?:Users|home)/)[^/\s\"'`]+"), r"\1USER"),
    Rule("uk_phone", _c(r"(?:\+44\s?7\d{3}|\b07\d{3})\s?\d{3}\s?\d{3}\b"), "<PHONE>"),
    Rule("intl_phone", _c(r"\+\d{1,3}[\s\-]\(?\d{1,4}\)?(?:[\s\-]\d{2,4}){2,4}\b"), "<PHONE>"),
    Rule("public_ip", _c(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), _redact_ip),
]


def load_local_terms(path: Path = LOCAL_TERMS_FILE) -> list[str]:
    if not path.exists():
        return []
    lines = (ln.strip() for ln in path.read_text().splitlines())
    return [ln for ln in lines if ln and not ln.startswith("#")]


def term_rules(terms: list[str]) -> list[Rule]:
    """Whole-word, case-insensitive redaction of names and other personal terms."""
    rules = []
    for term in sorted(set(terms), key=len, reverse=True):
        pattern = _c(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", re.IGNORECASE)
        rules.append(Rule("personal_term", pattern, "<NAME>"))
    return rules


class Scrubber:
    def __init__(self, extra_terms: list[str] | None = None) -> None:
        self.rules = SECRET_RULES + PII_RULES + term_rules(extra_terms or [])
        self.counts: Counter[str] = Counter()

    def text(self, s: str) -> str:
        """Apply every rule. Counts actual replacements only: a conditional rule that matches but
        keeps the text (e.g. a git SHA under the high-entropy rule) is not counted."""
        for rule in self.rules:
            s = rule.pattern.sub(lambda m, r=rule: self._apply(r, m), s)
        return s

    def _apply(self, rule: Rule, m: re.Match[str]) -> str:
        out = rule.replace(m) if callable(rule.replace) else m.expand(rule.replace)
        if out != m.group(0):
            self.counts[rule.name] += 1
        return out

    def value(self, v: object) -> object:
        """Scrub every string inside a JSON-like value (dict keys are left alone)."""
        if isinstance(v, str):
            return self.text(v)
        if isinstance(v, dict):
            return {k: self.value(x) for k, x in v.items()}
        if isinstance(v, list):
            return [self.value(x) for x in v]
        return v
