from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from xrag.models.manifest import Manifest


class BaseArtifactStore(ABC):
    """Abstract interface for writing pipeline artifacts."""

    @abstractmethod
    def save_manifest(self, manifest: Manifest) -> Path:
        """Persist the run manifest.

        Args:
            manifest: Manifest payload to save.

        Returns:
            Path to the written artifact.
        """
        raise NotImplementedError

    @abstractmethod
    def save_telemetry(self, payload: dict[str, Any]) -> Path:
        """Persist telemetry output.

        Args:
            payload: Telemetry payload to save.

        Returns:
            Path to the written artifact.
        """
        raise NotImplementedError

    @abstractmethod
    def save_parser_output(self, outputs: dict[str, Any]) -> Path:
        """Persist raw parser outputs.

        Args:
            outputs: Raw parser outputs keyed by document id.

        Returns:
            Path to the written artifact file.
        """
        raise NotImplementedError
