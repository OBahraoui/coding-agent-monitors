"""Scan every tracked file, and every line added by unpushed commits, for secrets. Run before a push.
With no upstream branch yet, the whole history counts as unpushed.

Uses detect-secrets' named detectors, without the noisy entropy plugins. Prints file, line and
detector, never the match itself. Exits 1 on any finding outside ALLOWED.

Usage: uv run python scripts/secret_scan.py
"""

from __future__ import annotations

import re
import subprocess
import sys

from detect_secrets.core.scan import scan_line
from detect_secrets.settings import transient_settings

ALLOWED = {"tests/test_scrub.py"}  # deliberately fake keys that test the scrubber
SKIP = {"uv.lock"}  # package hashes
PLUGINS = [
    "AWSKeyDetector",
    "ArtifactoryDetector",
    "AzureStorageKeyDetector",
    "BasicAuthDetector",
    "CloudantDetector",
    "DiscordBotTokenDetector",
    "GitHubTokenDetector",
    "GitLabTokenDetector",
    "IbmCloudIamDetector",
    "JwtTokenDetector",
    "MailchimpDetector",
    "NpmDetector",
    "OpenAIDetector",
    "PrivateKeyDetector",
    "PypiTokenDetector",
    "SendGridDetector",
    "SlackDetector",
    "SquareOAuthDetector",
    "StripeDetector",
    "TelegramBotTokenDetector",
    "TwilioKeyDetector",
]
EXTRA = re.compile(r"sk-ant-[\w-]{20,}|\bhf_[A-Za-z0-9]{20,}|\ba[ks]-[A-Za-z0-9]{20,}")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def findings(line: str) -> list[str]:
    hits = [s.type for s in scan_line(line)]
    return hits + (["Anthropic, Hugging Face or Modal token"] if EXTRA.search(line) else [])


def tracked_lines():
    for path in git("ls-files").splitlines():
        if path not in SKIP:
            with open(path, encoding="utf-8", errors="replace") as f:
                for i, line in enumerate(f, 1):
                    yield path, i, line


def unpushed_range() -> str:
    try:
        git("rev-parse", "--verify", "@{upstream}")
    except subprocess.CalledProcessError:
        return "HEAD"
    return "@{upstream}..HEAD"


def unpushed_lines():
    path = ""
    for i, line in enumerate(git("log", "-p", "--no-color", unpushed_range()).splitlines(), 1):
        if line.startswith("+++ "):
            path = line[4:].removeprefix("b/")
        elif line.startswith("+") and path not in SKIP:
            yield path, i, line[1:]


def main() -> int:
    bad = n = 0
    with transient_settings({"plugins_used": [{"name": p} for p in PLUGINS]}):
        for where, lines in (("tracked", tracked_lines()), ("unpushed", unpushed_lines())):
            for path, i, line in lines:
                n += 1
                for kind in findings(line):
                    allowed = path in ALLOWED
                    bad += not allowed
                    print(f"{'allowed' if allowed else 'FOUND'} [{where}] {path}:{i} {kind}")
    print(f"{n} lines scanned, {bad} findings")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
