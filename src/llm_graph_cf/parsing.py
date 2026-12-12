"""Extraction of the dictionary filled by the LLM from its free-text answer.

The parsing rules are kept exactly as in the evaluation used for the stored
responses, so that the scores computed on them do not change.
"""

from __future__ import annotations

import ast
import re
import warnings
from typing import Any

_CODE_BLOCK = re.compile(r"```(.*?)```", re.DOTALL)
_INFOS_ASSIGNMENT = re.compile(r"infos\s*=\s*(\{.*?\})", re.DOTALL)
_TRAILING_DICT = re.compile(r"\s*(\{.*?\})\s*$", re.DOTALL)
_SINGLE_QUOTED_STRING = re.compile(r"(')((?:[^'\\]|\\.)*?)'")


def extract_infos_dict(text: str) -> dict[str, Any] | None:
    """Return the ``infos`` dictionary contained in ``text``, or ``None``.

    The dictionary is looked for in the first fenced code block or, if there is
    none, in the first ``infos = {...}`` assignment. It must close the block and
    be a valid Python literal.
    """
    match = _CODE_BLOCK.search(text) or _INFOS_ASSIGNMENT.search(text)
    if match is None:
        return None
    dict_match = _TRAILING_DICT.search(match.group(1).strip())
    if dict_match is None:
        return None
    try:
        with warnings.catch_warnings():
            # Answers may contain invalid escapes such as "\(": Python only warns about them.
            warnings.simplefilter("ignore", SyntaxWarning)
            value = ast.literal_eval(_escape_apostrophes(dict_match.group(1)))
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def _escape_apostrophes(text: str) -> str:
    """Escape the apostrophes inside single-quoted string literals."""

    def escape(match: re.Match[str]) -> str:
        quote, content = match.groups()
        escaped = content.replace("'", "\\'")
        return f"{quote}{escaped}'"

    return _SINGLE_QUOTED_STRING.sub(escape, text)
