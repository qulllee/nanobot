"""Factory for creating memory backends based on configuration."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from nanobot.agent.memory_base import MemoryBackend
    from nanobot.config.schema import MemoryConfig


def create_memory_backend(config: MemoryConfig, workspace: Path) -> MemoryBackend:
    """Create a memory backend based on the configuration.

    Returns ``MemoryStore`` (local Markdown) by default; switches to
    ``Mem0Backend`` when ``config.backend == "mem0"``.
    """
    backend = config.backend

    if backend == "mem0":
        from nanobot.agent.memory_mem0 import Mem0Backend

        logger.info("Using Mem0 memory backend (user_id={})", config.user_id)
        return Mem0Backend(config=config.mem0 or {}, user_id=config.user_id)

    # Default: local Markdown files (current behaviour, zero change)
    from nanobot.agent.memory import MemoryStore

    return MemoryStore(workspace)
