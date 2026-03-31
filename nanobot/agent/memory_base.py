"""Abstract memory backend protocol for pluggable memory systems."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from nanobot.providers.base import LLMProvider


@runtime_checkable
class MemoryBackend(Protocol):
    """All memory implementations must satisfy this interface.

    The built-in ``MemoryStore`` (local Markdown files) satisfies it via duck
    typing with zero changes.  Alternative backends (Mem0, ChromaDB, …) should
    implement the same three methods.
    """

    def get_memory_context(self, query: str = "") -> str:
        """Return relevant long-term memory formatted for the system prompt.

        Parameters
        ----------
        query:
            Optional natural-language query (e.g. the latest user message) used
            by semantic backends to retrieve the most relevant memories.  Backends
            that don't support semantic search may ignore this parameter.
        """
        ...

    async def consolidate(
        self,
        messages: list[dict],
        provider: LLMProvider,
        model: str,
    ) -> bool:
        """Consolidate conversation messages into persistent long-term memory.

        Returns ``True`` on success (or when the chunk was safely archived via
        fallback), ``False`` to signal a transient failure that may be retried.
        """
        ...

    def append_history(self, entry: str) -> None:
        """Append a timestamped entry to the history log."""
        ...
