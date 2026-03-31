"""Mem0 memory backend implementation."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from loguru import logger

if TYPE_CHECKING:
    from nanobot.providers.base import LLMProvider


class Mem0Backend:
    """Memory backend powered by `mem0ai <https://github.com/mem0ai/mem0>`_.

    Satisfies the :class:`~nanobot.agent.memory_base.MemoryBackend` protocol.
    """

    def __init__(self, config: dict[str, Any], user_id: str = "default"):
        try:
            from mem0 import Memory
        except ImportError as exc:
            raise ImportError(
                "mem0ai is required for the Mem0 memory backend. "
                "Install it with: pip install 'nanobot[mem0]'"
            ) from exc

        self.user_id = user_id
        self._memory = Memory.from_config(config) if config else Memory()
        logger.info("Mem0 memory backend initialised (user_id={})", user_id)

    # ------------------------------------------------------------------
    # MemoryBackend protocol
    # ------------------------------------------------------------------

    def get_memory_context(self, query: str = "") -> str:
        """Return relevant long-term memories formatted for the system prompt.

        When *query* is provided, uses semantic search to retrieve the most
        relevant memories.  Falls back to ``get_all`` when *query* is empty.
        """
        try:
            if query:
                results = self._memory.search(query=query, user_id=self.user_id, limit=20)
                results = results.get("results", []) if isinstance(results, dict) else results
            else:
                all_memories = self._memory.get_all(user_id=self.user_id)
                results = all_memories.get("results", []) if isinstance(all_memories, dict) else all_memories
                results = results[:20]
            if not results:
                return ""
            lines = [f"- {m['memory']}" for m in results if m.get("memory")]
            return "## Long-term Memory\n" + "\n".join(lines) if lines else ""
        except Exception:
            logger.exception("Mem0 get_memory_context failed, returning empty")
            return ""

    async def consolidate(
        self,
        messages: list[dict],
        provider: LLMProvider,
        model: str,
    ) -> bool:
        """Extract and store memories from conversation messages.

        Mem0 uses its own LLM to extract facts, so *provider* and *model*
        are not used here — they belong to the Mem0 internal config.
        """
        if not messages:
            return True

        text_parts: list[str] = []
        for m in messages:
            content = m.get("content")
            if not content:
                continue
            if isinstance(content, list):
                # Multimodal blocks: extract text parts only
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        text_parts.append(f"{m['role']}: {block['text']}")
            elif isinstance(content, str):
                text_parts.append(f"{m['role']}: {content}")

        if not text_parts:
            return True

        text = "\n".join(text_parts)
        try:
            self._memory.add(text, user_id=self.user_id)
            logger.info("Mem0 consolidation done for {} messages", len(messages))
            return True
        except Exception:
            logger.exception("Mem0 consolidation failed")
            return False

    def append_history(self, entry: str) -> None:
        """Append a history entry as a memory with ``type: history`` metadata."""
        try:
            self._memory.add(
                entry,
                user_id=self.user_id,
                metadata={"type": "history"},
            )
        except Exception:
            logger.exception("Mem0 append_history failed")

    # ------------------------------------------------------------------
    # Extended CRUD (used by /memory slash commands)
    # ------------------------------------------------------------------

    def search_memories(self, query: str, limit: int = 10) -> list[dict]:
        """Semantic search over stored memories."""
        try:
            results = self._memory.search(query=query, user_id=self.user_id, limit=limit)
            return results.get("results", []) if isinstance(results, dict) else results
        except Exception:
            logger.exception("Mem0 search_memories failed")
            return []

    def list_memories(self, limit: int = 20) -> list[dict]:
        """List all memories for the current user."""
        try:
            all_mem = self._memory.get_all(user_id=self.user_id)
            results = all_mem.get("results", []) if isinstance(all_mem, dict) else all_mem
            return results[:limit]
        except Exception:
            logger.exception("Mem0 list_memories failed")
            return []

    def update_memory(self, memory_id: str, content: str) -> bool:
        """Update the content of a specific memory by ID."""
        try:
            self._memory.update(memory_id=memory_id, data=content)
            return True
        except Exception:
            logger.exception("Mem0 update_memory failed for id={}", memory_id)
            return False

    def delete_memory(self, memory_id: str) -> bool:
        """Delete a specific memory by ID."""
        try:
            self._memory.delete(memory_id=memory_id)
            return True
        except Exception:
            logger.exception("Mem0 delete_memory failed for id={}", memory_id)
            return False
