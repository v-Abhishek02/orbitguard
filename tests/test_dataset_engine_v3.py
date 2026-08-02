from __future__ import annotations

import json
from pathlib import Path

from backend.catalogue_stratified_selector import CatalogueCandidate
from backend.dataset_quality_service import DatasetQualityService
from backend.dataset_registry import DatasetRegistry
from backend.orbitguard_core import OrbitGuardCore
from backend.risk_aware_selector import RiskAwareSelector


def _manifest(dataset_id: str, high_groups: int, *, eligible: bool = False) -> dict:
    return {
        "dataset_id": dataset_id,
        "created_at_utc": "2026-08-02T00:00:00+00:00",
        "source_mode": "TEST",
        "accepted_sequences": 7000,
        "propagated_state_rows": 5_000_000,
        "rejected_sequences": 100,
        "class_distribution": {"LOW": 5000, "MED": 1500, "HIGH": 500},
        "unique_groups_by_class": {"LOW": 2000, "MED": 250, "HIGH": high_groups},
        "propagation_rejections": {"stale_or_missing": 100_000},
        "quality": {"score": 0.5},
        "training_eligibility": {"eligible": eligible, "blockers": []},
    }


def test_quality_reports_exact_high_group_gap() -> None:
    report = DatasetQualityService().evaluate(_manifest("dataset-a", 8))
    assert report["training_ready"] is False
    assert report["readiness"]["class_gaps"]["HIGH"]["additional_groups_required"] == 12
    assert report["grade"] in {"C", "D", "F", "B"}


def test_registry_best_does_not_assume_latest(tmp_path: Path) -> None:
    registry = DatasetRegistry(tmp_path)
    weaker = _manifest("newer-but-weaker", 8)
    stronger = _manifest("older-eligible", 30, eligible=True)
    stronger["created_at_utc"] = "2026-08-01T00:00:00+00:00"
    weaker["created_at_utc"] = "2026-08-02T00:00:00+00:00"
    registry.register(stronger)
    registry.register(weaker)
    assert registry.latest()["dataset_id"] == "newer-but-weaker"
    assert registry.best()["dataset_id"] == "older-eligible"


def test_core_blocks_training_when_dataset_is_not_ready(tmp_path: Path) -> None:
    registry = DatasetRegistry(tmp_path)
    manifest = _manifest("dataset-a", 8)
    paths = registry.paths_for("dataset-a")
    paths.version_dir.mkdir(parents=True)
    paths.manifest.write_text(json.dumps(manifest), encoding="utf-8")
    registry.register(manifest)
    snapshot = OrbitGuardCore(tmp_path).snapshot()
    assert snapshot["dataset"]["ready"] is False
    assert snapshot["decisions"]["train_cnn_bilstm"] is False


def test_risk_selection_uses_high_anchors_and_is_reproducible(tmp_path: Path, monkeypatch) -> None:
    dataset_dir = tmp_path / "dataset-a"
    dataset_dir.mkdir()
    (dataset_dir / "samples.jsonl").write_text(
        json.dumps({
            "risk": "HIGH",
            "group_id": "1:2",
            "object1_norad_id": 1,
            "object2_norad_id": 2,
        }) + "\n",
        encoding="utf-8",
    )
    candidates = [
        CatalogueCandidate(
            norad_id=index,
            name=f"Object {index}",
            object_type="PAYLOAD" if index % 2 else "DEBRIS",
            country_code="US",
            epoch="2026-08-01T00:00:00",
            mean_altitude_km=500.0 + index,
            inclination_deg=50.0 + index / 10,
            altitude_band="500-800",
            inclination_band="30-60",
            priority=index in {1, 2},
        )
        for index in range(1, 31)
    ]
    selector = RiskAwareSelector()
    monkeypatch.setattr(selector.base, "load_catalogue", lambda path: [{} for _ in candidates])
    iterator = iter(candidates)
    monkeypatch.setattr(selector.base, "_candidate", lambda record, priority: next(iterator))
    monkeypatch.setattr(
        selector.base,
        "select",
        lambda **kwargs: {"objects": [item.as_dict() for item in candidates]},
    )
    first = selector.select(
        catalogue_path=tmp_path / "catalogue.json",
        base_dataset_dir=dataset_dir,
        max_objects=20,
        seed=42,
        target_high_groups=20,
    )

    selector2 = RiskAwareSelector()
    monkeypatch.setattr(selector2.base, "load_catalogue", lambda path: [{} for _ in candidates])
    iterator2 = iter(candidates)
    monkeypatch.setattr(selector2.base, "_candidate", lambda record, priority: next(iterator2))
    monkeypatch.setattr(
        selector2.base,
        "select",
        lambda **kwargs: {"objects": [item.as_dict() for item in candidates]},
    )
    second = selector2.select(
        catalogue_path=tmp_path / "catalogue.json",
        base_dataset_dir=dataset_dir,
        max_objects=20,
        seed=42,
        target_high_groups=20,
    )
    assert first["selection_id"] == second["selection_id"]
    assert {1, 2}.issubset(first["selected_norad_ids"])
    assert first["additional_high_groups_required"] == 19
