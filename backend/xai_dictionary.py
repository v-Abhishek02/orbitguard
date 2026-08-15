"""Human-readable feature dictionary used by the XAI layer."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FeatureDefinition:
    key: str
    label: str
    unit: str | None
    description: str
    higher_means: str
    category: str


_FEATURES: dict[str, FeatureDefinition] = {
    "miss_distance_km": FeatureDefinition(
        "miss_distance_km", "Miss distance", "km",
        "Predicted closest separation between the two objects.",
        "lower encounter separation and usually greater concern", "CONJUNCTION",
    ),
    "relative_velocity_km_s": FeatureDefinition(
        "relative_velocity_km_s", "Relative velocity", "km/s",
        "Relative encounter speed of the two objects.",
        "greater encounter energy and less reaction tolerance", "CONJUNCTION",
    ),
    "time_to_closest_approach_seconds": FeatureDefinition(
        "time_to_closest_approach_seconds", "Time to closest approach", "s",
        "Remaining time before the predicted closest approach.",
        "more planning time; lower values require faster review", "CONJUNCTION",
    ),
    "confidence": FeatureDefinition(
        "confidence", "Model confidence", None,
        "Maximum calibrated class probability reported by the model.",
        "greater model certainty, not necessarily greater physical risk", "MODEL",
    ),
    "uncertainty": FeatureDefinition(
        "uncertainty", "Predictive uncertainty", None,
        "Normalized uncertainty associated with the model output.",
        "less reliable model evidence", "MODEL",
    ),
    "graph_congestion": FeatureDefinition(
        "graph_congestion", "Orbital neighbourhood congestion", None,
        "Graph-level estimate of local interaction density.",
        "a more crowded neighbourhood and higher secondary-event concern", "GNN",
    ),
    "secondary_risk_probability": FeatureDefinition(
        "secondary_risk_probability", "Secondary-risk probability", None,
        "Estimated probability of another relevant risky relationship in the neighbourhood.",
        "greater secondary-conjunction concern", "GNN",
    ),
    "position_residual_km": FeatureDefinition(
        "position_residual_km", "Physics position residual", "km",
        "Difference between the learned physics output and its governed reference.",
        "weaker physical consistency", "PINN",
    ),
    "velocity_residual_km_s": FeatureDefinition(
        "velocity_residual_km_s", "Physics velocity residual", "km/s",
        "Velocity inconsistency measured by the physics model.",
        "weaker physical consistency", "PINN",
    ),
    "ppo_reward": FeatureDefinition(
        "ppo_reward", "Policy reward", None,
        "Governed simulation reward assigned to the proposed maneuver.",
        "better simulated policy utility within the current environment", "PPO",
    ),
    "delta_v_m_s": FeatureDefinition(
        "delta_v_m_s", "Maneuver delta-v", "m/s",
        "Magnitude of the candidate velocity change.",
        "greater fuel and mission impact", "PPO",
    ),
}


class XAIFeatureDictionary:
    def get(self, key: str) -> FeatureDefinition | None:
        return _FEATURES.get(key)

    def describe(self, key: str) -> dict[str, str | None]:
        item = self.get(key)
        if item is None:
            return {
                "key": key,
                "label": key.replace("_", " ").title(),
                "unit": None,
                "description": "No governed description is registered for this feature.",
                "higher_means": "unknown",
                "category": "UNREGISTERED",
            }
        return {
            "key": item.key,
            "label": item.label,
            "unit": item.unit,
            "description": item.description,
            "higher_means": item.higher_means,
            "category": item.category,
        }

    def all(self) -> list[dict[str, str | None]]:
        return [self.describe(key) for key in sorted(_FEATURES)]


xai_feature_dictionary = XAIFeatureDictionary()
