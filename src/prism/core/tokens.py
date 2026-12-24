"""A rough token count, for when no provider has said."""

import json
from collections.abc import Mapping, Sequence
from typing import Any

from prism.providers.base import Message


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
