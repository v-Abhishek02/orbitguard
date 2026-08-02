"""Local, versioned dataset registry for ORBITGUARD research datasets.

The operational Supabase database remains the source for live mission data.
Large immutable training artifacts are stored locally (or in Colab/Drive) and
registered through small JSON manifests and dataset cards for reproducibility.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DatasetPaths:
    root: Path
    version_dir: Path
    manifest: Path
    card: Path
    arrays: Path
    samples: Path


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def stable_dataset_id(identity_payload: dict[str, Any]) -> str:
    digest = hashlib.sha256(canonical_json(identity_payload).encode("utf-8")).hexdigest()[:16]
    return f"orbitguard-dataset-{digest}"


class DatasetRegistry:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.registry_path = self.root / "registry.json"

    def paths_for(self, dataset_id: str) -> DatasetPaths:
        version_dir = self.root / dataset_id
        return DatasetPaths(
            root=self.root,
            version_dir=version_dir,
            manifest=version_dir / "dataset_manifest.json",
            card=version_dir / "DATASET_CARD.md",
            arrays=version_dir / "dataset_arrays.npz",
            samples=version_dir / "samples.jsonl",
        )

    def _read_registry(self) -> dict[str, Any]:
        if not self.registry_path.exists():
            return {"schema_version": "dataset-registry-v1", "datasets": []}
        return json.loads(self.registry_path.read_text(encoding="utf-8"))

    def register(self, manifest: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        registry = self._read_registry()
        datasets = [
            item for item in registry.get("datasets", [])
            if item.get("dataset_id") != manifest.get("dataset_id")
        ]
        datasets.append({
            "dataset_id": manifest["dataset_id"],
            "created_at_utc": manifest["created_at_utc"],
            "source_mode": manifest.get("source_mode"),
            "accepted_sequences": manifest.get("accepted_sequences", 0),
            "class_distribution": manifest.get("class_distribution", {}),
            "quality_score": manifest.get("quality", {}).get("score", 0.0),
            "quality_grade": manifest.get("quality", {}).get("grade"),
            "training_eligible": manifest.get("training_eligibility", {}).get("eligible", False),
            "unique_groups_by_class": manifest.get("unique_groups_by_class", {}),
            "manifest_path": str(self.paths_for(manifest["dataset_id"]).manifest),
        })
        datasets.sort(key=lambda item: item.get("created_at_utc", ""))
        registry["datasets"] = datasets
        registry["updated_at_utc"] = utc_now_iso()
        self.registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")

    def latest(self) -> dict[str, Any] | None:
        registry = self._read_registry()
        datasets = registry.get("datasets", [])
        return datasets[-1] if datasets else None

    def best(self) -> dict[str, Any] | None:
        """Return the strongest registered dataset without assuming newest is best."""
        datasets = self._read_registry().get("datasets", [])
        if not datasets:
            return None
        return max(
            datasets,
            key=lambda item: (
                bool(item.get("training_eligible", False)),
                float(item.get("quality_score", 0.0) or 0.0),
                int(item.get("accepted_sequences", 0) or 0),
            ),
        )


def render_dataset_card(manifest: dict[str, Any]) -> str:
    classes = manifest.get("class_distribution", {})
    rejection = manifest.get("rejection_reasons", {})
    quality = manifest.get("quality", {})
    eligibility = manifest.get("training_eligibility", {})
    source = manifest.get("source_summary", {})

    class_lines = "\n".join(f"- **{name}:** {count:,}" for name, count in sorted(classes.items())) or "- None"
    rejection_lines = "\n".join(
        f"- **{name}:** {count:,}" for name, count in sorted(rejection.items(), key=lambda item: -item[1])
    ) or "- None"
    blocker_lines = "\n".join(f"- {item}" for item in eligibility.get("blockers", [])) or "- None"

    return f"""# ORBITGUARD Dataset Card

## Identity

- **Dataset ID:** `{manifest['dataset_id']}`
- **Created (UTC):** {manifest['created_at_utc']}
- **Schema:** `{manifest.get('schema_version')}`
- **Source mode:** `{manifest.get('source_mode')}`
- **Coordinate frame:** TEME Cartesian
- **Sequence shape:** `{manifest.get('sequence_shape')}`
- **Feature values per sequence:** {manifest.get('feature_values_per_sequence', 0):,}

## Scope

- **Historical start:** {manifest.get('historical_start_utc')}
- **Historical end:** {manifest.get('historical_end_utc')}
- **Requested objects:** {source.get('requested_objects', 0):,}
- **Historical GP records:** {source.get('historical_gp_records', 0):,}
- **Propagated state rows:** {manifest.get('propagated_state_rows', 0):,}
- **Accepted sequences:** {manifest.get('accepted_sequences', 0):,}
- **Unique NORAD objects:** {manifest.get('unique_objects', 0):,}
- **Unique NORAD-pair groups:** {manifest.get('unique_pair_groups', 0):,}

## Class distribution

{class_lines}

## Integrity and rejection summary

{rejection_lines}

## Quality governance

- **Quality score:** {quality.get('score', 0.0):.3f}
- **Training eligible:** {eligibility.get('eligible', False)}
- **Minimum samples per class:** {eligibility.get('minimum_samples_per_class')}
- **Minimum unique groups per class:** {eligibility.get('minimum_groups_per_class')}

### Training blockers

{blocker_lines}

## Methodology

Historical element sets are obtained from Space-Track GP_History and propagated with SGP4 at historical UTC epochs. KD-Tree screening is performed at each propagation epoch. Each accepted sample contains 20 causal timesteps and 18 TEME state features. No random orbital trajectories, interpolation, or synthetic state filling are used. Complete sorted NORAD pairs remain the group key for leakage-resistant validation.

## Intended use

Research training and offline evaluation of ORBITGUARD risk models. This dataset is not an operational collision-probability product and must not be used to authorize spacecraft maneuvers without covariance-aware analysis and human review.
"""
