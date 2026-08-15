"""Configuration for ORBITGUARD Phases 1 through 5."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"
load_dotenv(ENV_FILE, override=True)


def _positive_int(name: str, default: int) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer, received {raw!r}.") from exc
    if value <= 0:
        raise RuntimeError(f"{name} must be greater than zero.")
    return value


def _csv_ints(name: str) -> tuple[int, ...]:
    values: list[int] = []
    for raw in os.getenv(name, "").split(","):
        raw = raw.strip()
        if not raw:
            continue
        try:
            values.append(int(raw))
        except ValueError as exc:
            raise RuntimeError(f"{name} must contain comma-separated integers.") from exc
    return tuple(values)


@dataclass(frozen=True)
class Settings:
    project_root: Path = PROJECT_ROOT
    tle_dir: Path = PROJECT_ROOT / "backend" / "data" / "tle"
    runtime_dir: Path = PROJECT_ROOT / "backend" / "data" / "runtime"

    space_track_username: str = os.getenv("SPACE_TRACK_USERNAME", "").strip()
    space_track_password: str = os.getenv("SPACE_TRACK_PASSWORD", "").strip()
    tle_refresh_hours: int = _positive_int("TLE_REFRESH_HOURS", 6)
    propagation_interval_seconds: int = _positive_int(
        "PROPAGATION_INTERVAL_SECONDS", 30
    )
    startup_refresh: bool = os.getenv("STARTUP_REFRESH", "true").strip().lower() in {
        "1", "true", "yes", "on"
    }
    websocket_max_objects: int = _positive_int("WEBSOCKET_MAX_OBJECTS", 5000)
    conjunction_high_km: float = float(os.getenv("CONJUNCTION_HIGH_KM", "5"))
    conjunction_medium_km: float = float(os.getenv("CONJUNCTION_MEDIUM_KM", "20"))
    conjunction_low_km: float = float(os.getenv("CONJUNCTION_LOW_KM", "50"))
    conjunction_max_events: int = _positive_int("CONJUNCTION_MAX_EVENTS", 5000)
    conjunction_stream_limit: int = _positive_int("CONJUNCTION_STREAM_LIMIT", 500)

    # Phase 4 database persistence. The application remains live if disabled.
    database_enabled: bool = os.getenv("DATABASE_ENABLED", "false").strip().lower() in {
        "1", "true", "yes", "on"
    }
    database_url: str = os.getenv("DATABASE_URL", "").strip()
    database_pool_size: int = _positive_int("DATABASE_POOL_SIZE", 3)
    database_max_overflow: int = _positive_int("DATABASE_MAX_OVERFLOW", 2)
    database_snapshot_interval_seconds: int = _positive_int(
        "DATABASE_SNAPSHOT_INTERVAL_SECONDS", 300
    )
    database_max_events_per_scan: int = _positive_int(
        "DATABASE_MAX_EVENTS_PER_SCAN", 100
    )
    database_event_cooldown_seconds: int = _positive_int(
        "DATABASE_EVENT_COOLDOWN_SECONDS", 300
    )
    database_persist_risks_raw: str = os.getenv(
        "DATABASE_PERSIST_RISKS", "HIGH,MED"
    )
    database_watch_norad_ids: tuple[int, ...] = _csv_ints("DATABASE_WATCH_NORAD_IDS")


    # Phase 7A AI foundation. Model artifacts are never committed to Git.
    ai_model_dir: Path = Path(os.getenv("AI_MODEL_DIR", str(PROJECT_ROOT / "backend" / "data" / "models"))).expanduser()
    ai_dataset_min_samples: int = _positive_int("AI_DATASET_MIN_SAMPLES", 100)

    # Dataset Engine: offline historical backfill and versioned research datasets.
    dataset_engine_root: Path = Path(os.getenv(
        "DATASET_ENGINE_ROOT",
        str(PROJECT_ROOT / "backend" / "data" / "dataset_engine"),
    )).expanduser()
    dataset_engine_query_chunk_size: int = _positive_int(
        "DATASET_ENGINE_QUERY_CHUNK_SIZE", 40
    )
    dataset_engine_request_pause_seconds: float = float(
        os.getenv("DATASET_ENGINE_REQUEST_PAUSE_SECONDS", "2.0")
    )
    dataset_engine_max_tle_age_hours: float = float(
        os.getenv("DATASET_ENGINE_MAX_TLE_AGE_HOURS", "36")
    )
    dataset_engine_step_seconds: int = _positive_int(
        "DATASET_ENGINE_STEP_SECONDS", 300
    )
    dataset_engine_screening_radius_km: float = float(
        os.getenv("DATASET_ENGINE_SCREENING_RADIUS_KM", "50")
    )
    dataset_engine_selection_seed: int = _positive_int(
        "DATASET_ENGINE_SELECTION_SEED", 42
    )
    dataset_engine_priority_limit: int = _positive_int(
        "DATASET_ENGINE_PRIORITY_LIMIT", 500
    )
    dataset_engine_target_high_groups: int = _positive_int(
        "DATASET_ENGINE_TARGET_HIGH_GROUPS", 30
    )
    dataset_engine_risk_neighbour_fraction: float = float(
        os.getenv("DATASET_ENGINE_RISK_NEIGHBOUR_FRACTION", "0.75")
    )
    dataset_engine_min_samples_per_class: int = _positive_int(
        "DATASET_ENGINE_MIN_SAMPLES_PER_CLASS", 200
    )
    dataset_engine_min_groups_per_class: int = _positive_int(
        "DATASET_ENGINE_MIN_GROUPS_PER_CLASS", 20
    )

    # Phase 7E final governed CNN-BiLSTM training.
    ai_early_stopping_patience: int = _positive_int(
        "AI_EARLY_STOPPING_PATIENCE", 12
    )
    ai_reduce_lr_patience: int = _positive_int(
        "AI_REDUCE_LR_PATIENCE", 5
    )
    ai_threshold_grid_step: float = float(
        os.getenv("AI_THRESHOLD_GRID_STEP", "0.025")
    )
    ai_threshold_med_max: float = float(
        os.getenv("AI_THRESHOLD_MED_MAX", "1.45")
    )

    # Phase 8A physics-informed orbital-consistency model.
    pinn_dt_seconds: float = float(os.getenv("PINN_DT_SECONDS", "300"))
    pinn_use_j2: bool = os.getenv("PINN_USE_J2", "true").strip().lower() in {
        "1", "true", "yes", "on"
    }
    pinn_physics_loss_weight: float = float(
        os.getenv("PINN_PHYSICS_LOSS_WEIGHT", "0.15")
    )
    pinn_dropout: float = float(os.getenv("PINN_DROPOUT", "0.20"))
    pinn_l2_strength: float = float(os.getenv("PINN_L2_STRENGTH", "0.00001"))
    pinn_learning_rate: float = float(os.getenv("PINN_LEARNING_RATE", "0.001"))
    pinn_gradient_clip_norm: float = float(os.getenv("PINN_GRADIENT_CLIP_NORM", "1.0"))
    pinn_early_stopping_patience: int = _positive_int(
        "PINN_EARLY_STOPPING_PATIENCE", 12
    )
    pinn_reduce_lr_patience: int = _positive_int(
        "PINN_REDUCE_LR_PATIENCE", 5
    )

    # Phase 8B.1 simulation-only PPO maneuver environment.
    ppo_horizon_seconds: float = float(os.getenv("PPO_HORIZON_SECONDS", "7200"))
    ppo_simulation_step_seconds: float = float(
        os.getenv("PPO_SIMULATION_STEP_SECONDS", "60")
    )
    ppo_max_delta_v_m_s: float = float(os.getenv("PPO_MAX_DELTA_V_M_S", "1.0"))
    ppo_max_lead_time_seconds: float = float(
        os.getenv("PPO_MAX_LEAD_TIME_SECONDS", "3600")
    )
    ppo_min_altitude_km: float = float(os.getenv("PPO_MIN_ALTITUDE_KM", "180"))
    ppo_target_miss_distance_km: float = float(
        os.getenv("PPO_TARGET_MISS_DISTANCE_KM", "20")
    )
    # Phase 8B.2 governed discrete PPO training.
    ppo_scenario_registry_dir: Path = Path(os.getenv("PPO_SCENARIO_REGISTRY_DIR", str(project_root / "backend/data/mission_scenarios")))
    ppo_learning_rate: float = float(os.getenv("PPO_LEARNING_RATE", "0.0003"))
    ppo_gamma: float = float(os.getenv("PPO_GAMMA", "0.99"))
    ppo_gae_lambda: float = float(os.getenv("PPO_GAE_LAMBDA", "0.95"))
    ppo_clip_ratio: float = float(os.getenv("PPO_CLIP_RATIO", "0.20"))
    ppo_entropy_coefficient: float = float(os.getenv("PPO_ENTROPY_COEFFICIENT", "0.01"))
    ppo_value_coefficient: float = float(os.getenv("PPO_VALUE_COEFFICIENT", "0.50"))
    ppo_update_epochs: int = _positive_int("PPO_UPDATE_EPOCHS", 4)
    ppo_batch_size: int = _positive_int("PPO_BATCH_SIZE", 128)
    ppo_evaluation_scenarios: int = _positive_int("PPO_EVALUATION_SCENARIOS", 300)

    # Phase 8B.2.1 reward and evaluation governance.
    ppo_min_useful_improvement_km: float = float(
        os.getenv("PPO_MIN_USEFUL_IMPROVEMENT_KM", "0.001")
    )
    ppo_gate_overall_safety_acceptance: float = float(
        os.getenv("PPO_GATE_OVERALL_SAFETY_ACCEPTANCE", "0.95")
    )
    ppo_gate_high_safety_acceptance: float = float(
        os.getenv("PPO_GATE_HIGH_SAFETY_ACCEPTANCE", "0.95")
    )
    ppo_gate_max_unsafe_proposal_rate: float = float(
        os.getenv("PPO_GATE_MAX_UNSAFE_PROPOSAL_RATE", "0.05")
    )
    ppo_gate_overall_positive_improvement_rate: float = float(
        os.getenv("PPO_GATE_OVERALL_POSITIVE_IMPROVEMENT_RATE", "0.70")
    )
    ppo_gate_high_positive_improvement_rate: float = float(
        os.getenv("PPO_GATE_HIGH_POSITIVE_IMPROVEMENT_RATE", "0.80")
    )
    ppo_gate_low_no_maneuver_correctness: float = float(
        os.getenv("PPO_GATE_LOW_NO_MANEUVER_CORRECTNESS", "0.70")
    )

    # Phase 8C.1 temporal orbital graph dataset engine.
    gnn_dataset_root: Path = Path(os.getenv(
        "GNN_DATASET_ROOT",
        str(PROJECT_ROOT / "backend" / "data" / "gnn_datasets"),
    )).expanduser()
    gnn_max_nodes: int = _positive_int("GNN_MAX_NODES", 32)
    gnn_max_edges: int = _positive_int("GNN_MAX_EDGES", 128)
    gnn_max_graphs: int = _positive_int("GNN_MAX_GRAPHS", 5000)
    gnn_min_graphs: int = _positive_int("GNN_MIN_GRAPHS", 500)
    gnn_min_unique_groups: int = _positive_int("GNN_MIN_UNIQUE_GROUPS", 100)
    gnn_epoch_window_minutes: float = float(os.getenv("GNN_EPOCH_WINDOW_MINUTES", "60"))
    gnn_neighbourhood_radius_km: float = float(os.getenv("GNN_NEIGHBOURHOOD_RADIUS_KM", "2000"))
    gnn_min_nodes_per_graph: int = _positive_int("GNN_MIN_NODES_PER_GRAPH", 8)
    gnn_min_graphs_per_class: int = _positive_int("GNN_MIN_GRAPHS_PER_CLASS", 50)
    gnn_min_groups_per_class: int = _positive_int("GNN_MIN_GROUPS_PER_CLASS", 10)
    gnn_min_secondary_positive_rate: float = float(os.getenv("GNN_MIN_SECONDARY_POSITIVE_RATE", "0.02"))

    # Phase 8C.2 temporal edge-aware GAT training.
    gnn_temporal_units: int = _positive_int("GNN_TEMPORAL_UNITS", 48)
    gnn_graph_units: int = _positive_int("GNN_GRAPH_UNITS", 96)
    gnn_dropout: float = float(os.getenv("GNN_DROPOUT", "0.20"))
    gnn_l2_strength: float = float(os.getenv("GNN_L2_STRENGTH", "0.00001"))
    gnn_learning_rate: float = float(os.getenv("GNN_LEARNING_RATE", "0.0005"))
    gnn_gradient_clip_norm: float = float(os.getenv("GNN_GRADIENT_CLIP_NORM", "1.0"))
    gnn_early_stopping_patience: int = _positive_int("GNN_EARLY_STOPPING_PATIENCE", 10)
    gnn_reduce_lr_patience: int = _positive_int("GNN_REDUCE_LR_PATIENCE", 4)

    # Phase 8C.2.2 leakage-safe GNN governance.
    gnn_model_approved: bool = os.getenv("GNN_MODEL_APPROVED", "false").strip().lower() in {
        "1", "true", "yes", "on"
    }
    gnn_model_mode: str = os.getenv("GNN_MODEL_MODE", "RESEARCH_BASELINE").strip().upper()
    gnn_allow_live_inference: bool = os.getenv("GNN_ALLOW_LIVE_INFERENCE", "false").strip().lower() in {
        "1", "true", "yes", "on"
    }
    gnn_remove_target_derived_features: bool = os.getenv(
        "GNN_REMOVE_TARGET_DERIVED_FEATURES", "true"
    ).strip().lower() in {"1", "true", "yes", "on"}
    gnn_require_chronological_coverage: bool = os.getenv(
        "GNN_REQUIRE_CHRONOLOGICAL_COVERAGE", "true"
    ).strip().lower() in {"1", "true", "yes", "on"}
    gnn_require_epoch_isolation: bool = os.getenv(
        "GNN_REQUIRE_EPOCH_ISOLATION", "true"
    ).strip().lower() in {"1", "true", "yes", "on"}
    gnn_require_unseen_object_evaluation: bool = os.getenv(
        "GNN_REQUIRE_UNSEEN_OBJECT_EVALUATION", "true"
    ).strip().lower() in {"1", "true", "yes", "on"}

    # Phase 8D unified AI experiment registry.
    experiment_registry_root: Path = Path(os.getenv(
        "EXPERIMENT_REGISTRY_ROOT",
        str(PROJECT_ROOT / "backend" / "data" / "experiment_registry"),
    )).expanduser()

    # Phase 9C immutable mission replay registry.
    mission_replay_root: Path = Path(os.getenv(
        "MISSION_REPLAY_ROOT",
        str(PROJECT_ROOT / "backend" / "data" / "mission_replays"),
    )).expanduser()

    # Phase 10A.1 live digital-twin state quality governance.
    digital_twin_stale_seconds: int = _positive_int(
        "DIGITAL_TWIN_STALE_SECONDS", 120
    )
    digital_twin_degraded_altitude_km: float = float(
        os.getenv("DIGITAL_TWIN_DEGRADED_ALTITUDE_KM", "180")
    )

    # Phase 5 authentication and mission operations.
    auth_enabled: bool = os.getenv("AUTH_ENABLED", "true").strip().lower() in {
        "1", "true", "yes", "on"
    }
    supabase_url: str = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    auth_audience: str = os.getenv("AUTH_AUDIENCE", "authenticated").strip()
    auth_default_role: str = os.getenv("AUTH_DEFAULT_ROLE", "GUEST").strip().upper()
    auth_admin_emails_raw: str = os.getenv("AUTH_ADMIN_EMAILS", "").strip()

    @property
    def auth_admin_emails(self) -> tuple[str, ...]:
        return tuple(
            value.strip().lower()
            for value in self.auth_admin_emails_raw.split(",")
            if value.strip()
        )

    cors_origins_raw: str = os.getenv(
        "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    )

    @property
    def database_persist_risks(self) -> tuple[str, ...]:
        return tuple(
            value.strip().upper()
            for value in self.database_persist_risks_raw.split(",")
            if value.strip()
        )

    @property
    def cors_origins(self) -> list[str]:
        return [x.strip() for x in self.cors_origins_raw.split(",") if x.strip()]

    def validate_space_track(self) -> None:
        missing = []
        if not self.space_track_username:
            missing.append("SPACE_TRACK_USERNAME")
        if not self.space_track_password:
            missing.append("SPACE_TRACK_PASSWORD")
        if missing:
            names = ", ".join(missing)
            raise RuntimeError(f"Missing {names} in {ENV_FILE}.")


settings = Settings()
settings.tle_dir.mkdir(parents=True, exist_ok=True)
settings.runtime_dir.mkdir(parents=True, exist_ok=True)
settings.dataset_engine_root.mkdir(parents=True, exist_ok=True)
