import torch
import torch.nn as nn
from torch.distributions import Categorical


class PPOActorCritic(nn.Module):

    def __init__(self, observation_dim=2565, action_dim=4):
        super().__init__()

        self.shared = nn.Sequential(
            nn.Linear(observation_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh()
        )

        self.actor = nn.Linear(256, action_dim)
        self.critic = nn.Linear(256, 1)

    def forward(self, observation):
        features = self.shared(observation)
        action_logits = self.actor(features)
        state_value = self.critic(features).squeeze(-1)

        return action_logits, state_value

    def select_action(self, observation, deterministic=False):

        if not torch.is_tensor(observation):
            observation = torch.tensor(
                observation, dtype=torch.float32
            )

        if observation.ndim == 1:
            observation = observation.unsqueeze(0)

        device = next(self.parameters()).device
        observation = observation.to(device)

        with torch.no_grad():
            logits, value = self.forward(observation)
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


ACTION_NAMES = {
    0: "PROCESS",
    1: "SKIP",
    2: "JUMP AHEAD",
    3: "STOP"
}
