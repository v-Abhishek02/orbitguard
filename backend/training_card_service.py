"""Reproducible training-card writer for future CNN/PINN/PPO runs."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def write_training_card(output_dir: Path, payload: dict[str, Any]) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    normalized = dict(payload)
    normalized.setdefault("created_at_utc", datetime.now(timezone.utc).isoformat())
    json_path = output_dir / "training_card.json"
    md_path = output_dir / "TRAINING_CARD.md"
    json_path.write_text(json.dumps(normalized, indent=2, default=str), encoding="utf-8")

    metrics = normalized.get("metrics", {})
    lines = [
        "# ORBITGUARD Training Card",
        "",
        f"- **Model:** {normalized.get('model_name')}",
        f"- **Model version:** {normalized.get('model_version')}",
        f"- **Dataset ID:** `{normalized.get('dataset_id')}`",
        f"- **Dataset quality score:** {normalized.get('dataset_quality_score')}",
        f"- **Dataset quality grade:** {normalized.get('dataset_quality_grade')}",
        f"- **Dataset training eligible:** {normalized.get('dataset_training_eligible')}",
        f"- **Feature schema:** `{normalized.get('feature_schema_version')}`",
        f"- **Seed:** {normalized.get('seed')}",
        f"- **Epochs requested:** {normalized.get('epochs_requested')}",
        f"- **Epochs completed:** {normalized.get('epochs_completed')}",
        f"- **Batch size:** {normalized.get('batch_size')}",
        f"- **Loss:** {normalized.get('loss')}",
        f"- **Optimizer:** {normalized.get('optimizer')}",
        f"- **Activation decision:** {normalized.get('activation_decision')}",
        f"- **Source experiment:** {normalized.get('source_experiment_id')}",
        f"- **Decision policy:** {normalized.get('decision_policy')}",
        "",
        "## Metrics",
        "",
    ]
    for name, value in sorted(metrics.items()):
        lines.append(f"- **{name}:** {value}")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path
