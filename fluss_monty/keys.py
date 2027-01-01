"""Call keys: how a run made again finds the calls it made."""

import collections
import hashlib
import json
from collections.abc import Mapping
from typing import Any


class CallKeys:
    """The call keys of one run: ``alias:digest:n``, the ``n``-th call of that alias with those arguments."""

    def __init__(self) -> None:
        """No call made yet."""
        self._made: collections.Counter[tuple[str, str]] = collections.Counter()

    def next(self, alias: str, kwargs: Mapping[str, Any]) -> str:
        """The key of this call (wire values, so JSON is their canonical form)."""
        canonical = json.dumps(kwargs, sort_keys=True, separators=(",", ":"), default=str)
        digest = hashlib.sha256(canonical.encode()).hexdigest()[:16]
        self._made[(alias, digest)] += 1
        return f"{alias}:{digest}:{self._made[(alias, digest)]}"
