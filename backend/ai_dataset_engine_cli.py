"""Command-line interface for the ORBITGUARD Dataset Engine."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

from backend.catalogue_selection_manifest import selection_summary
from backend.catalogue_stratified_selector import (
    CatalogueStratifiedSelector,
    load_selection_ids,
)
from backend.config import settings
from backend.historical_dataset_engine import HistoricalDatasetEngine
from backend.historical_gp_fetcher import HistoricalGPFetcher
from backend.tle_fetcher import load_saved_records
from backend.dataset_readiness_service import DatasetReadinessService
from backend.orbitguard_core import OrbitGuardCore
from backend.risk_aware_selector import RiskAwareSelector


def parse_utc(value: str) -> datetime:
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        result = result.replace(tzinfo=timezone.utc)
    return result.astimezone(timezone.utc)


def _priority_ids_from_database(limit: int) -> list[int]:
    """Read conjunction-active NORAD IDs without depending on fixed column names."""
    if not settings.database_enabled or not settings.database_url:
        return []
    try:
        from sqlalchemy import create_engine, inspect, text

        engine = create_engine(settings.database_url, pool_pre_ping=True)
        inspector = inspect(engine)
        tables = set(inspector.get_table_names())
        table = next(
            (name for name in ("conjunction_events", "conjunctions") if name in tables),
            None,
        )
        if table is None:
            return []
        columns = {column["name"] for column in inspector.get_columns(table)}
        pair_options = (
            ("object1_norad_id", "object2_norad_id"),
            ("primary_norad_id", "secondary_norad_id"),
            ("norad_id_1", "norad_id_2"),
        )
        pair = next((value for value in pair_options if set(value) <= columns), None)
        if pair is None:
            return []
        first, second = pair
        time_column = next(
            (name for name in ("assessment_epoch_utc", "detected_at", "created_at") if name in columns),
            None,
        )
        ordering = f" ORDER BY {time_column} DESC" if time_column else ""
        query = text(
            f"SELECT {first} AS first_id, {second} AS second_id "
            f"FROM {table}{ordering} LIMIT :limit"
        )
        ids: list[int] = []
        with engine.connect() as connection:
            for row in connection.execute(query, {"limit": int(limit)}):
                for value in row:
                    if value is not None:
                        ids.append(int(value))
        engine.dispose()
        return list(dict.fromkeys(ids))
    except Exception:
        # Selection remains usable when the operational database is offline.
        return []


def load_ids(args: argparse.Namespace) -> list[int]:
    if getattr(args, "selection", None):
        return load_selection_ids(Path(args.selection))
    if getattr(args, "norad_file", None):
        return sorted(
            {
                int(line.strip())
                for line in Path(args.norad_file).read_text().splitlines()
                if line.strip()
            }
        )
    records = load_saved_records()
    ids = [record.norad_id for record in records]
    if getattr(args, "max_objects", None):
        ids = ids[: args.max_objects]
    return ids


def command_select(args: argparse.Namespace) -> None:
    priority_ids: Iterable[int] = ()
    if args.priority_from_database:
        priority_ids = _priority_ids_from_database(args.priority_limit)
    selector = CatalogueStratifiedSelector()
    payload = selector.select(
        catalogue_path=Path(args.catalogue),
        max_objects=args.max_objects,
        seed=args.seed,
        priority_ids=priority_ids,
    )
    selector.write_manifest(payload, Path(args.output))
    print(json.dumps(selection_summary(Path(args.output)), indent=2))




def command_risk_select(args: argparse.Namespace) -> None:
    dataset_root = Path(args.output_root)
    base_dataset_dir = dataset_root / args.base_dataset
    payload = RiskAwareSelector().select(
        catalogue_path=Path(args.catalogue),
        base_dataset_dir=base_dataset_dir,
        max_objects=args.max_objects,
        seed=args.seed,
        target_high_groups=args.target_high_groups,
        neighbour_fraction=args.neighbour_fraction,
    )
    RiskAwareSelector.write_manifest(payload, Path(args.output))
    print(json.dumps({
        key: payload.get(key)
        for key in (
            "selection_id", "base_dataset_id", "selected_objects",
            "high_anchor_objects", "existing_high_groups",
            "target_high_groups", "additional_high_groups_required",
            "object_type_distribution", "altitude_band_distribution",
            "inclination_band_distribution",
        )
    }, indent=2))


def command_quality(args: argparse.Namespace) -> None:
    service = DatasetReadinessService(
        Path(args.output_root),
        min_samples_per_class=args.min_samples_per_class,
        min_groups_per_class=args.min_groups_per_class,
    )
    print(json.dumps(service.report(args.dataset), indent=2))


def command_core_status(args: argparse.Namespace) -> None:
    core = OrbitGuardCore(
        Path(args.output_root),
        min_samples_per_class=args.min_samples_per_class,
        min_groups_per_class=args.min_groups_per_class,
    )
    print(json.dumps(core.snapshot(), indent=2))


def command_fetch(args: argparse.Namespace) -> None:
    end = parse_utc(args.end) if args.end else datetime.now(timezone.utc)
    start = parse_utc(args.start) if args.start else end - timedelta(days=args.days)
    ids = load_ids(args)
    result = HistoricalGPFetcher().fetch(
        ids,
        start=start,
        end=end,
        output_path=Path(args.output),
        resume=not args.no_resume,
    )
    result["selection_path"] = args.selection
    print(json.dumps(result, indent=2))


def command_build(args: argparse.Namespace) -> None:
    end = parse_utc(args.end)
    start = parse_utc(args.start)
    engine = HistoricalDatasetEngine(output_root=Path(args.output_root))
    result = engine.build(
        gp_history_path=Path(args.gp_history),
        start=start,
        end=end,
        step_seconds=args.step_seconds,
        screening_radius_km=args.screening_radius_km,
        max_tle_age_hours=args.max_tle_age_hours,
        max_sequences_per_class=args.max_sequences_per_class,
        min_samples_per_class=args.min_samples_per_class,
        min_groups_per_class=args.min_groups_per_class,
    )
    print(json.dumps(result, indent=2))


def command_status(args: argparse.Namespace) -> None:
    from backend.dataset_registry import DatasetRegistry

    registry = DatasetRegistry(Path(args.output_root))
    payload = registry._read_registry()  # CLI read-only inspection
    print(json.dumps(payload, indent=2))


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="ORBITGUARD Dataset Engine")
    sub = result.add_subparsers(dest="command", required=True)

    select = sub.add_parser("select", help="Create a reproducible stratified catalogue selection")
    select.add_argument("--catalogue", default="backend/data/tle/latest_tles.json")
    select.add_argument("--max-objects", type=int, default=2000)
    select.add_argument("--seed", type=int, default=settings.dataset_engine_selection_seed)
    select.add_argument("--priority-from-database", action="store_true")
    select.add_argument("--priority-limit", type=int, default=settings.dataset_engine_priority_limit)
    select.add_argument(
        "--output",
        default="backend/data/dataset_engine/selections/stratified_selection.json",
    )
    select.set_defaults(func=command_select)

    risk_select = sub.add_parser(
        "risk-select",
        help="Create a targeted selection around underrepresented HIGH-risk groups",
    )
    risk_select.add_argument("--catalogue", default="backend/data/tle/latest_tles.json")
    risk_select.add_argument("--base-dataset", required=True)
    risk_select.add_argument("--target-high-groups", type=int, default=settings.dataset_engine_target_high_groups)
    risk_select.add_argument("--max-objects", type=int, default=2000)
    risk_select.add_argument("--seed", type=int, default=settings.dataset_engine_selection_seed)
    risk_select.add_argument(
        "--neighbour-fraction",
        type=float,
        default=settings.dataset_engine_risk_neighbour_fraction,
    )
    risk_select.add_argument(
        "--output-root",
        default="backend/data/dataset_engine/datasets",
    )
    risk_select.add_argument(
        "--output",
        default="backend/data/dataset_engine/selections/risk_aware_selection.json",
    )
    risk_select.set_defaults(func=command_risk_select)

    quality = sub.add_parser("quality", help="Grade a dataset and show readiness gaps")
    quality.add_argument("--dataset", required=True)
    quality.add_argument("--output-root", default="backend/data/dataset_engine/datasets")
    quality.add_argument("--min-samples-per-class", type=int, default=settings.dataset_engine_min_samples_per_class)
    quality.add_argument("--min-groups-per-class", type=int, default=settings.dataset_engine_min_groups_per_class)
    quality.set_defaults(func=command_quality)

    core_status = sub.add_parser("core-status", help="Show the central ORBITGUARD orchestration snapshot")
    core_status.add_argument("--output-root", default="backend/data/dataset_engine/datasets")
    core_status.add_argument("--min-samples-per-class", type=int, default=settings.dataset_engine_min_samples_per_class)
    core_status.add_argument("--min-groups-per-class", type=int, default=settings.dataset_engine_min_groups_per_class)
    core_status.set_defaults(func=command_core_status)

    fetch = sub.add_parser("fetch", help="Download Space-Track GP_History records")
    fetch.add_argument("--start")
    fetch.add_argument("--end")
    fetch.add_argument("--days", type=int, default=7)
    fetch_source = fetch.add_mutually_exclusive_group()
    fetch_source.add_argument("--selection", help="Selection-manifest JSON produced by select")
    fetch_source.add_argument("--norad-file")
    fetch.add_argument("--max-objects", type=int, default=500)
    fetch.add_argument("--output", default="backend/data/dataset_engine/raw/gp_history.jsonl")
    fetch.add_argument("--no-resume", action="store_true")
    fetch.set_defaults(func=command_fetch)

    build = sub.add_parser("build", help="Propagate, screen, validate and version a dataset")
    build.add_argument("--gp-history", required=True)
    build.add_argument("--start", required=True)
    build.add_argument("--end", required=True)
    build.add_argument("--step-seconds", type=int, default=300)
    build.add_argument("--screening-radius-km", type=float, default=50.0)
    build.add_argument("--max-tle-age-hours", type=float, default=36.0)
    build.add_argument("--max-sequences-per-class", type=int, default=5000)
    build.add_argument("--min-samples-per-class", type=int, default=200)
    build.add_argument("--min-groups-per-class", type=int, default=20)
    build.add_argument("--output-root", default="backend/data/dataset_engine/datasets")
    build.set_defaults(func=command_build)

    status = sub.add_parser("status", help="Show local dataset registry")
    status.add_argument("--output-root", default="backend/data/dataset_engine/datasets")
    status.set_defaults(func=command_status)
    return result


def main() -> None:
    args = parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
