"""A rough token count, for when no provider has said."""

import json
from collections.abc import Mapping, Sequence
from typing import Any

from prism.providers.base import Message

# The most Claude charges for a picture is 4,784, checked on 2026-12-28:
# https://platform.claude.com/docs/en/agents-and-tools/tool-use/computer-use-tool
_PICTURE = 5_000
_OTHER_FILE = 50_000  # nobody knows before it's read


def at_most(messages: Sequence[Message], params: Mapping[str, Any]) -> int:
    """High on purpose, for money that's set aside before the cost is known.

    Two bytes a token, where ordinary text has about four, and dense text or other
    scripts fewer.
    """
    size, attached = len(_dump(params)), 0
    for message in messages:
        content = message.get("content")
        for part in content if isinstance(content, list) else ():
            if part.get("type") == "image_url":
                attached += _PICTURE
            elif "text" in part:
                size += len(_dump(part))
            else:
                attached += _OTHER_FILE
        rest = {k: v for k, v in message.items() if k != "content"}
        size += len(_dump(rest if isinstance(content, list) else message))
    return size // 2 + attached


def _dump(what: Any) -> bytes:
    return json.dumps(what, ensure_ascii=False).encode()


def count(messages: Sequence[Message], params: Mapping[str, Any] | None = None) -> int:
    """Roughly four characters a token."""
    params = params or {}
    text = sum(
        len(json.dumps(params[k])) for k in ("tools", "response_format") if k in params
    )
    for message in messages:
        content = message.get("content") or ""
        parts = [{"text": content}] if isinstance(content, str) else content
        text += sum(len(str(p.get("text") or "")) for p in parts)
        text += len(json.dumps(message.get("tool_calls") or ""))
    return text // 4
