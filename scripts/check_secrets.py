#!/usr/bin/env python3
"""Fail if a file contains something that looks like an API key, a token or a private key.

    python scripts/check_secrets.py             # the files of the repository (tracked or not ignored)
    python scripts/check_secrets.py FILE ...    # these files (the pre-commit hook passes the staged ones)
    python scripts/check_secrets.py --history   # every version of every file in the git history

Keys belong in environment variables, never in the repository (see the README).
Matches are printed masked, so the output can be shown in public CI logs.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Iterable, Iterator
from pathlib import PurePath
from typing import NamedTuple

# Key formats of the main providers, searched in every text file. A match counts only at the start
# of a word (checked in scan_text): a leading \b would make the search about 50 times slower.
PROVIDER_PATTERNS = {
    "xAI API key": r"xai-[A-Za-z0-9]{20,}",
    "Anthropic API key": r"sk-ant-[A-Za-z0-9_-]{20,}",
    "OpenAI API key": r"sk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{20,}",
    "Hugging Face token": r"hf_[A-Za-z0-9]{30,}",
    "Google API key": r"AIza[0-9A-Za-z_-]{35}",
    "Groq API key": r"gsk_[A-Za-z0-9]{20,}",
    "GitHub token": r"gh(?:[pousr]_[A-Za-z0-9]{36,}|ithub_pat_[A-Za-z0-9_]{22,})",
    "AWS access key": r"A[KS]IA[0-9A-Z]{16}\b",
    "private key": r"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----",
}
# A quoted value assigned to a name such as api_key, secret, token or password: only in code and
# configuration files, where it is unlikely to be ordinary text.
ASSIGNMENT_PATTERN = r"""(?i)\b[\w-]*(?:api[_-]?key|secret|token|password|passwd)[\w-]*["']?\s*[:=]\s*["'][^"'\s]{12,}["']"""
CODE_SUFFIXES = {".py", ".sh", ".toml", ".yaml", ".yml", ".cfg", ".ini", ".env", ".ipynb"}

_PROVIDERS = [(name, re.compile(pattern)) for name, pattern in PROVIDER_PATTERNS.items()]
_ASSIGNMENT = re.compile(ASSIGNMENT_PATTERN)


class Finding(NamedTuple):
    path: str
    line: int
    kind: str
    match: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.kind} ({mask(self.match)})"


def mask(text: str) -> str:
    return text[:6] + "..." if len(text) > 6 else "..."


def is_code(path: str) -> bool:
    name = PurePath(path).name
    return PurePath(path).suffix in CODE_SUFFIXES or name == ".env" or name.startswith(".env.")


def scan_text(path: str, text: str) -> list[Finding]:
    patterns = _PROVIDERS + ([("assigned secret", _ASSIGNMENT)] if is_code(path) else [])
    findings: dict[int, Finding] = {}  # one finding per line is enough
    for kind, pattern in patterns:
        for found in pattern.finditer(text):
            start = found.start()
            if start and (text[start - 1].isalnum() or text[start - 1] == "_"):  # inside a word, e.g. "task-"
                continue
            line = text.count("\n", 0, start) + 1
            findings.setdefault(line, Finding(path, line, kind, found.group()))
    return sorted(findings.values(), key=lambda finding: finding.line)


def scan_bytes(path: str, content: bytes) -> list[Finding]:
    if b"\0" in content:  # binary file
        return []
    return scan_text(path, content.decode("utf-8", errors="replace"))


def _git(*args: str, stdin: bytes | None = None) -> bytes:
    return subprocess.run(["git", *args], input=stdin, capture_output=True, check=True).stdout


def repository_files() -> list[str]:
    output = _git("ls-files", "-z", "--cached", "--others", "--exclude-standard")
    return [path for path in output.decode("utf-8").split("\0") if path]


def history_blobs() -> Iterator[tuple[str, bytes]]:
    """Every file version reachable from a branch or a tag, with one of its paths."""
    paths: dict[str, str] = {}
    for line in _git("rev-list", "--objects", "--all").decode("utf-8").splitlines():
        object_id, _, path = line.partition(" ")
        if path:
            paths.setdefault(object_id, path)
    output = _git("cat-file", "--batch", stdin="\n".join(paths).encode() + b"\n")
    position = 0
    while position < len(output):
        header_end = output.index(b"\n", position)
        object_id, object_type, size = output[position:header_end].decode().split()
        start = header_end + 1
        end = start + int(size)
        if object_type == "blob":
            yield paths[object_id], output[start:end]
        position = end + 1  # content is followed by a newline


def scan_files(paths: Iterable[str]) -> tuple[list[Finding], int]:
    findings, count = [], 0
    for path in paths:
        try:
            with open(path, "rb") as file:
                content = file.read()
        except (FileNotFoundError, IsADirectoryError):  # e.g. deleted but still listed
            continue
        findings += scan_bytes(path, content)
        count += 1
    return findings, count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", help="files to check (default: the files of the repository)")
    parser.add_argument("--history", action="store_true", help="check every version of every file in the history")
    args = parser.parse_args(argv)

    if args.history:
        findings, count = [], 0
        for path, content in history_blobs():
            findings += scan_bytes(path, content)
            count += 1
        scope = f"{count} file versions in the git history"
    else:
        findings, count = scan_files(args.files or repository_files())
        scope = f"{count} files"

    for finding in findings:
        print(finding)
    if findings:
        print(f"\n{len(findings)} possible secrets in {scope}. Move them to environment variables, and if a key "
              "was ever pushed, revoke it.", file=sys.stderr)  # fmt: skip
        return 1
    print(f"No secrets found in {scope}.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
