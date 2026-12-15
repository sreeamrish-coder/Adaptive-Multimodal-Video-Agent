import torch
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np


class PPOAgent:

    def __init__(
        self,
        model,
        optimizer=None,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        epochs=6,
        minibatch_size=128,
        entropy_coefficient=0.03,
        value_coefficient=0.5,
        device=None
    ):
        self.model = model
        self.device = device or next(model.parameters()).device

        self.optimizer = optimizer or torch.optim.Adam(
            self.model.parameters(),
            lr=learning_rate
        )

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.epochs = epochs
        self.minibatch_size = minibatch_size
        self.entropy_coefficient = entropy_coefficient
        self.value_coefficient = value_coefficient

    def select_action(self, observation, deterministic=False):
        if not torch.is_tensor(observation):
            observation = torch.tensor(
                observation, dtype=torch.float32
            )

        if observation.ndim == 1:
            observation = observation.unsqueeze(0)

        observation = observation.to(self.device)

        with torch.no_grad():
            logits, value = self.model(observation)
            distribution = Categorical(logits=logits)

            if deterministic:
                action = torch.argmax(logits, dim=-1)
            else:
                action = distribution.sample()

            log_probability = distribution.log_prob(action)

        return (
            action.item(),
            log_probability.item(),
            value.item()
        )

    def compute_gae(self, rewards, values, dones, next_value=0.0):
        advantages = []
        gae = 0.0

        values = list(values) + [next_value]

        for step in reversed(range(len(rewards))):
            nonterminal = 1.0 - float(dones[step])

            delta = (
                rewards[step]
                + self.gamma * values[step + 1] * nonterminal
                - values[step]
            )

            gae = (
                delta
                + self.gamma * self.gae_lambda
                * nonterminal * gae
            )

            advantages.insert(0, gae)

        returns = [
            advantage + value
            for advantage, value in zip(advantages, values[:-1])
        ]

        return advantages, returns

    def update(self, episodes):
        observations, actions = [], []
        old_log_probs, advantages, returns = [], [], []

        for episode in episodes:
            observations.extend(episode["observations"])
            actions.extend(episode["actions"])
            old_log_probs.extend(episode["log_probs"])
            advantages.extend(episode["advantages"])
            returns.extend(episode["returns"])

        if not actions:
            raise ValueError("No PPO experiences supplied.")

        observations = torch.as_tensor(
            np.asarray(observations),
            dtype=torch.float32,
            device=self.device
        )

        actions = torch.as_tensor(
            actions, dtype=torch.long, device=self.device
        )

        old_log_probs = torch.as_tensor(
            old_log_probs, dtype=torch.float32, device=self.device
        )

        advantages = torch.as_tensor(
            advantages, dtype=torch.float32, device=self.device
        )

        returns = torch.as_tensor(
            returns, dtype=torch.float32, device=self.device
        )

        if len(advantages) > 1:
            advantages = (
                advantages - advantages.mean()
            ) / (advantages.std(unbiased=False) + 1e-8)

        metrics = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "updates": 0
        }

        for _ in range(self.epochs):
            indices = torch.randperm(
                len(actions), device=self.device
            )

            for start in range(
                0, len(actions), self.minibatch_size
            ):
                batch = indices[
                    start:start + self.minibatch_size
                ]

                logits, values = self.model(observations[batch])
                distribution = Categorical(logits=logits)

                new_log_probs = distribution.log_prob(actions[batch])
                entropy = distribution.entropy().mean()

                ratios = torch.exp(
                    new_log_probs - old_log_probs[batch]
                )

                unclipped = ratios * advantages[batch]

                clipped = torch.clamp(
                    ratios,
                    1.0 - self.clip_epsilon,
                    1.0 + self.clip_epsilon
                ) * advantages[batch]

                policy_loss = -torch.min(
                    unclipped, clipped
                ).mean()

                value_loss = F.mse_loss(
                    values, returns[batch]
                )

                loss = (
                    policy_loss
                    + self.value_coefficient * value_loss
                    - self.entropy_coefficient * entropy
                )

                self.optimizer.zero_grad()
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_norm=0.5
                )

                self.optimizer.step()

                metrics["policy_loss"] += policy_loss.item()
                metrics["value_loss"] += value_loss.item()
                metrics["entropy"] += entropy.item()
                metrics["updates"] += 1

        count = max(metrics["updates"], 1)

        for key in ("policy_loss", "value_loss", "entropy"):
            metrics[key] /= count

        return metrics

    def save_checkpoint(self, path, metadata=None):
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "observation_dim": self.model.shared[0].in_features,
            "action_dim": self.model.actor.out_features,
            "optimizer_state_dict": self.optimizer.state_dict()
        }

        if metadata:
            checkpoint.update(metadata)

        torch.save(checkpoint, path)

    def load_checkpoint(self, path, load_optimizer=False):
        checkpoint = torch.load(
            path, map_location=self.device, weights_only=False
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"], strict=True
        )

        if (
            load_optimizer
            and "optimizer_state_dict" in checkpoint
        ):
            self.optimizer.load_state_dict(
                checkpoint["optimizer_state_dict"]
            )

        return checkpoint
