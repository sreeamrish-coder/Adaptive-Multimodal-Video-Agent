import numpy as np
import torch


def collect_episode(env, agent):
    observation = env.reset()

    episode = {
        "observations": [],
        "actions": [],
        "log_probs": [],
        "values": [],
        "rewards": [],
        "dones": []
    }

    total_reward = 0.0
    info = {}

    while True:
        action, log_prob, value = agent.select_action(
            observation,
            deterministic=False
        )

        next_observation, reward, done, info = env.step(action)

        episode["observations"].append(
            np.asarray(observation, dtype=np.float32)
        )
        episode["actions"].append(action)
        episode["log_probs"].append(log_prob)
        episode["values"].append(value)
        episode["rewards"].append(float(reward))
        episode["dones"].append(bool(done))

        total_reward += reward
        observation = next_observation

        if done:
            break

    advantages, returns = agent.compute_gae(
        episode["rewards"],
        episode["values"],
        episode["dones"]
    )

    episode["advantages"] = advantages
    episode["returns"] = returns

    episode["total_reward"] = total_reward
    episode["processed_frames"] = info.get(
        "processed_frames", 0
    )
    episode["total_frames"] = info.get(
        "total_frames", 0
    )
    episode["prediction"] = info.get("prediction")

    return episode


def train_ppo(
    env,
    agent,
    updates=100,
    episodes_per_update=48,
    checkpoint_path=None,
    save_every=10
):
    history = []

    for update in range(1, updates + 1):

        episodes = [
            collect_episode(env, agent)
            for _ in range(episodes_per_update)
        ]

        update_metrics = agent.update(episodes)

        mean_reward = float(np.mean([
            ep["total_reward"] for ep in episodes
        ]))

        mean_processed_ratio = float(np.mean([
            ep["processed_frames"] / max(ep["total_frames"], 1)
            for ep in episodes
        ]))

        record = {
            "update": update,
            "mean_reward": mean_reward,
            "processed_ratio": mean_processed_ratio,
            **update_metrics
        }

        history.append(record)

        print(
            f"Update {update}/{updates} | "
            f"Reward: {mean_reward:.4f} | "
            f"Processed ratio: {mean_processed_ratio:.4f} | "
            f"Policy loss: {update_metrics['policy_loss']:.4f}"
        )

        if (
            checkpoint_path is not None
            and (
                update % save_every == 0
                or update == updates
            )
        ):
            agent.save_checkpoint(
                checkpoint_path,
                metadata={"update": update}
            )

    return history


def save_training_history(history, output_path):
    import pandas as pd

    output_path = str(output_path)

    pd.DataFrame(history).to_csv(
        output_path,
        index=False
    )

    print("Training history saved:", output_path)
