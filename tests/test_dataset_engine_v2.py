from __future__ import annotations

import json
from pathlib import Path

from backend.catalogue_stratified_selector import (
    CatalogueStratifiedSelector,
    load_selection_ids,
)


def _catalogue(tmp_path: Path) -> Path:
    source = Path("backend/data/tle/latest_tles.json")
    payload = json.loads(source.read_text(encoding="utf-8"))
    records = payload["records"][:4000]
    path = tmp_path / "catalogue.json"
    path.write_text(json.dumps({"records": records}), encoding="utf-8")
    return path


def test_stratified_selection_is_reproducible(tmp_path: Path) -> None:
    catalogue = _catalogue(tmp_path)
    selector = CatalogueStratifiedSelector()
    first = selector.select(catalogue_path=catalogue, max_objects=120, seed=42)
    second = selector.select(catalogue_path=catalogue, max_objects=120, seed=42)
    assert first["selection_id"] == second["selection_id"]
    assert first["selected_norad_ids"] == second["selected_norad_ids"]
    assert first["selected_objects"] == 120


def test_selection_covers_multiple_orbital_strata(tmp_path: Path) -> None:
    catalogue = _catalogue(tmp_path)
    payload = CatalogueStratifiedSelector().select(
        catalogue_path=catalogue,
        max_objects=200,
        seed=7,
    )
    assert len(payload["object_type_distribution"]) >= 2
    assert len(payload["altitude_band_distribution"]) >= 2
    assert len(payload["inclination_band_distribution"]) >= 2
    assert len(payload["strata_distribution"]) >= 4


def test_priority_ids_are_included_and_manifest_is_loadable(tmp_path: Path) -> None:
    catalogue = _catalogue(tmp_path)
    records = json.loads(catalogue.read_text(encoding="utf-8"))["records"]
    priority = [int(records[10]["norad_id"]), int(records[20]["norad_id"])]
    selector = CatalogueStratifiedSelector()
    payload = selector.select(
        catalogue_path=catalogue,
        max_objects=80,
        seed=11,
        priority_ids=priority,
    )
    output = tmp_path / "selection.json"
    selector.write_manifest(payload, output)
    selected = load_selection_ids(output)
    assert set(priority).issubset(selected)
    assert output.with_suffix(".norad.txt").exists()
