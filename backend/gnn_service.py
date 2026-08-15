"""Read-only model discovery for Phase 8C.2."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from backend.config import settings


class GNNService:
    def experiments(self) -> list[dict[str, Any]]:
        results = []
        for path in sorted(settings.ai_model_dir.glob("gnn-final-*"), key=lambda p: p.stat().st_mtime, reverse=True):
            summary = path / "experiment_summary.json"
            if summary.exists():
                results.append(json.loads(summary.read_text(encoding="utf-8")))
        return results

    def latest(self) -> dict[str, Any] | None:
        experiments = self.experiments()
        return experiments[0] if experiments else None


gnn_service = GNNService()
