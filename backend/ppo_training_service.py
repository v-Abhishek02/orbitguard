"""Governed PPO training for discrete mission intents."""
from __future__ import annotations

import json
import random
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from backend.config import settings
from backend.ppo_curriculum_service import ppo_curriculum_service
from backend.ppo_environment import INTENTS, OrbitGuardManeuverEnvironment
from backend.ppo_evaluation_service import activation_gates, evaluate_policy
from backend.ppo_policy_model import build_actor_critic, save_policy
from backend.ppo_rollout_buffer import PPORolloutBuffer


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _sample_action(model, observation):
    import tensorflow as tf

    logits, value = model(np.asarray([observation], np.float32), training=False)
    probabilities = tf.nn.softmax(logits[0])
    action = int(tf.random.categorical(tf.math.log([probabilities]), 1)[0, 0].numpy())
    return (
        action,
        float(value[0, 0].numpy()),
        float(tf.math.log(probabilities[action] + 1e-8).numpy()),
    )


def _update(model, optimizer, batch, clip=.2, entropy_coef=.01, value_coef=.5, epochs=4, batch_size=128):
    import tensorflow as tf

    sample_count = len(batch["actions"])
    indexes = np.arange(sample_count)
    losses: list[float] = []
    for _ in range(epochs):
        np.random.shuffle(indexes)
        for start in range(0, sample_count, batch_size):
            idx = indexes[start:start + batch_size]
            with tf.GradientTape() as tape:
                logits, values = model(batch["observations"][idx], training=True)
                logp_all = tf.nn.log_softmax(logits)
                probabilities = tf.nn.softmax(logits)
                one_hot = tf.one_hot(batch["actions"][idx], len(INTENTS))
                logp = tf.reduce_sum(one_hot * logp_all, axis=1)
                ratio = tf.exp(logp - batch["old_log_probs"][idx])
                advantages = batch["advantages"][idx]
                clipped = tf.clip_by_value(ratio, 1 - clip, 1 + clip) * advantages
                policy_loss = -tf.reduce_mean(tf.minimum(ratio * advantages, clipped))
                value_loss = tf.reduce_mean(tf.square(tf.squeeze(values, 1) - batch["returns"][idx]))
                entropy = -tf.reduce_mean(tf.reduce_sum(probabilities * logp_all, axis=1))
                total = policy_loss + value_coef * value_loss - entropy_coef * entropy
            gradients = tape.gradient(total, model.trainable_variables)
            optimizer.apply_gradients(zip(gradients, model.trainable_variables))
            losses.append(float(total.numpy()))
    return float(np.mean(losses))


def _selection_score(evaluation: dict) -> float:
    overall = evaluation["overall"]
    high = evaluation["per_risk_class"]["HIGH"]
    low = evaluation["per_risk_class"]["LOW"]
    return float(
        2.0 * overall["mean_reward"]
        + 5.0 * overall["positive_improvement_rate"]
        + 4.0 * high["positive_improvement_rate"]
        + 2.0 * overall["safety_acceptance_rate"]
        + 1.5 * low["no_maneuver_correctness"]
        + 5.0 * max(overall["mean_improvement_km"], -1.0)
        - 5.0 * overall["unsafe_action_proposal_rate"]
    )


def train_ppo(*, epochs: int = 40, episodes_per_epoch: int = 256, seeds=(42, 123, 2026)):
    root = Path(settings.ai_model_dir) / f"ppo-final-{_utc_stamp()}"
    root.mkdir(parents=True, exist_ok=True)
    candidates = []
    experiment_start = time.perf_counter()

    for seed_index, seed in enumerate(seeds, start=1):
        random.seed(seed)
        np.random.seed(seed)
        import tensorflow as tf
        tf.keras.utils.set_random_seed(seed)
        model, optimizer = build_actor_critic(21, len(INTENTS), settings.ppo_learning_rate)
        history = []
        print(f"\n[PPO] Seed {seed} ({seed_index}/{len(seeds)}) started", flush=True)

        for epoch in range(epochs):
            epoch_start = time.perf_counter()
            stage = ppo_curriculum_service.stage_for_epoch(epoch, epochs)
            scenarios = ppo_curriculum_service.generate(stage, episodes_per_epoch, seed + epoch)
            buffer = PPORolloutBuffer()
            rewards: list[float] = []
            accepted: list[bool] = []
            positive: list[bool] = []

            for scenario in scenarios:
                env = OrbitGuardManeuverEnvironment(scenario)
                observation, _ = env.reset()
                action, value, log_probability = _sample_action(model, observation)
                _, reward, _, _, info = env.step(action)
                buffer.add(observation, action, reward, value, log_probability, True)
                rewards.append(reward)
                accepted.append(bool(info["safety"]["accepted"]))
                positive.append(bool(info["reward"]["useful_improvement"]))

            loss = _update(
                model,
                optimizer,
                buffer.arrays(settings.ppo_gamma, settings.ppo_gae_lambda),
                settings.ppo_clip_ratio,
                settings.ppo_entropy_coefficient,
                settings.ppo_value_coefficient,
                settings.ppo_update_epochs,
                settings.ppo_batch_size,
            )
            elapsed = time.perf_counter() - epoch_start
            row = {
                "epoch": epoch + 1,
                "stage": stage,
                "mean_reward": float(np.mean(rewards)),
                "safety_acceptance_rate": float(np.mean(accepted)),
                "positive_improvement_rate": float(np.mean(positive)),
                "loss": loss,
                "elapsed_seconds": elapsed,
            }
            history.append(row)
            remaining = elapsed * (epochs - epoch - 1)
            print(
                f"[PPO] seed={seed} epoch={epoch + 1}/{epochs} stage={stage} "
                f"reward={row['mean_reward']:.4f} safety={row['safety_acceptance_rate']:.3f} "
                f"positive={row['positive_improvement_rate']:.3f} loss={loss:.4f} "
                f"elapsed={elapsed:.1f}s seed_eta={remaining / 60:.1f}m",
                flush=True,
            )

        evaluation = evaluate_policy(
            model,
            ppo_curriculum_service.generate(
                "MIXED", settings.ppo_evaluation_scenarios, seed + 9999
            ),
        )
        gates = activation_gates(evaluation)
        score = _selection_score(evaluation)
        candidate_dir = root / f"seed-{seed}"
        save_policy(model, candidate_dir, {
            "seed": seed,
            "history": history,
            "evaluation": evaluation,
            "activation_gates": gates,
            "selection_score": score,
        })
        candidates.append((score, seed, candidate_dir, evaluation, history, gates))
        print(
            f"[PPO] Seed {seed} complete: score={score:.4f}, gates_passed={gates['passed']}",
            flush=True,
        )

    # Prefer candidates that pass governance; otherwise retain the best diagnostic candidate.
    passing = [candidate for candidate in candidates if candidate[5]["passed"]]
    selected = max(passing or candidates, key=lambda item: item[0])
    selected_dir = root / "selected_model"
    shutil.copytree(selected[2], selected_dir)

    summary = {
        "experiment_id": root.name,
        "model_type": "PPO_MISSION_INTENT_GOVERNED_V2",
        "candidate_seeds": list(seeds),
        "selected_seed": selected[1],
        "selection_score": selected[0],
        "selection_preferred_passing_candidate": bool(passing),
        "evaluation": selected[3],
        "activation_gates": selected[5],
        "candidate_summaries": [
            {
                "seed": candidate[1],
                "selection_score": candidate[0],
                "activation_gates": candidate[5],
                "evaluation": candidate[3],
            }
            for candidate in candidates
        ],
        "simulation_only": True,
        "operator_approval_required": True,
        "autonomous_maneuver_execution": False,
        "artifact_dir": str(selected_dir),
        "elapsed_seconds": time.perf_counter() - experiment_start,
    }
    (root / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
