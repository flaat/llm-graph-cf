"""The secret check of scripts/check_secrets.py.

The fake keys are assembled at run time, so that this file contains no key-like text.
"""

import importlib.util
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_secrets", REPO_ROOT / "scripts" / "check_secrets.py")
assert spec is not None and spec.loader is not None
check_secrets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_secrets)

BODY = "aB3dE5gH7jK9mN1pQ4sT6vW8yZ0cF2hJ"  # 32 characters, letters and digits

FAKE_KEYS = {
    "xAI API key": "xai" + "-" + BODY,
    "Anthropic API key": "sk" + "-ant-" + BODY,
    "OpenAI API key": "sk" + "-proj-" + BODY,
    "Hugging Face token": "hf" + "_" + BODY,
    "Google API key": "AI" + "za" + BODY + "abc",
    "Groq API key": "gsk" + "_" + BODY,
    "GitHub token": "ghp" + "_" + BODY + "abcd",
    "AWS access key": "AK" + "IA" + BODY[:16].upper(),
    "private key": "-----BEGIN RSA " + "PRIVATE KEY-----",
}


@pytest.mark.parametrize("kind", FAKE_KEYS)
def test_provider_keys_are_found_in_any_text_file(kind):
    text = f'first line\nconfig = {{"key": "{FAKE_KEYS[kind]}"}}\n'
    (finding,) = check_secrets.scan_text("data/results/answers.json", text)
    assert (finding.line, finding.kind) == (2, kind)
    assert FAKE_KEYS[kind] not in str(finding)  # printed masked


def test_assigned_secrets_are_found_only_in_code():
    line = "XAI_API_KEY = " + '"' + "x1y2z3" * 4 + '"\n'
    assert [f.kind for f in check_secrets.scan_text("src/client.py", line)] == ["assigned secret"]
    assert [f.kind for f in check_secrets.scan_text(".env.local", line)] == ["assigned secret"]
    assert check_secrets.scan_text("data/results/answers.json", line) == []


@pytest.mark.parametrize(
    "line",
    [
        'api_key = os.environ["XAI_API_KEY"]',
        "max_tokens: int = 2048",
        'tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-14B-Instruct-GPTQ-Int4")',
        "a task-specific, risk-aware model",
    ],
)
def test_ordinary_code_is_not_reported(line):
    assert check_secrets.scan_text("src/module.py", line) == []


def test_binary_files_are_skipped():
    assert check_secrets.scan_bytes("figure.png", b"\x89PNG\0" + FAKE_KEYS["xAI API key"].encode()) == []


def test_the_repository_contains_no_secrets():
    try:
        files = subprocess.run(
            ["git", "ls-files", "-z"], cwd=REPO_ROOT, capture_output=True, check=True
        ).stdout.decode().split("\0")
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    findings, count = check_secrets.scan_files(str(REPO_ROOT / path) for path in files if path)
    assert count > 0
    assert findings == []
