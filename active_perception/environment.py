import random
import numpy as np
import torch


class ActivePerceptionEnvironment:

    def __init__(
        self,
        dataframe,
        label_to_id,
        gru_model,
        device,
        jump_size=5,
        process_cost=0.03,
        skip_cost=0.005,
        jump_cost=0.01
    ):
        self.dataframe = dataframe.reset_index(drop=True)
        self.label_to_id = label_to_id
        self.gru_model = gru_model
        self.device = device

        self.jump_size = jump_size
        self.process_cost = process_cost
        self.skip_cost = skip_cost
        self.jump_cost = jump_cost

        self.feature_dim = 1281
        self.observation_dim = 2565
        self.action_dim = 4

        self.current_row = None
        self.sequence = None
        self.true_label = None

        self.cursor = 0
        self.selected_features = []
        self.previous_probability = 0.0
        self.done = True

    def reset(self, index=None):
        if index is None:
            index = random.randrange(len(self.dataframe))

        self.current_row = self.dataframe.iloc[index]

        self.sequence = np.load(
            self.current_row["feature_path"]
        ).astype(np.float32)

        if self.sequence.ndim != 2:
            raise ValueError("Feature sequence must be a 2D array.")

        if self.sequence.shape[1] != self.feature_dim:
            raise ValueError(
                f"Expected feature dimension {self.feature_dim}, "
                f"got {self.sequence.shape[1]}"
            )

        self.true_label = self.label_to_id[
            self.current_row["label"]
        ]

        self.cursor = 0
        self.selected_features = []
        self.previous_probability = 0.0
        self.done = False

        return self.get_observation()

    def get_observation(self):
        current_feature = np.zeros(
            self.feature_dim, dtype=np.float32
        )

        if self.cursor < len(self.sequence):
            current_feature = self.sequence[self.cursor]

        if self.selected_features:
            accumulated_feature = np.mean(
                np.stack(self.selected_features),
                axis=0
            ).astype(np.float32)
        else:
            accumulated_feature = np.zeros(
                self.feature_dim, dtype=np.float32
            )

        sequence_length = max(len(self.sequence), 1)

        progress = self.cursor / sequence_length
        selected_ratio = (
            len(self.selected_features) / sequence_length
        )
        remaining_ratio = (
            max(len(self.sequence) - self.cursor, 0)
            / sequence_length
        )

        observation = np.concatenate([
            current_feature,
            accumulated_feature,
            np.array(
                [progress, selected_ratio, remaining_ratio],
                dtype=np.float32
            )
        ]).astype(np.float32)

        return observation

    def get_prediction_probability(self):
        if not self.selected_features:
            return 0.0, None

        selected_sequence = np.stack(
            self.selected_features
        ).astype(np.float32)

        x = torch.tensor(
            selected_sequence,
            dtype=torch.float32
        ).unsqueeze(0).to(self.device)

        lengths = torch.tensor(
            [len(selected_sequence)],
            dtype=torch.long
        )

        self.gru_model.eval()

        with torch.no_grad():
            logits, _ = self.gru_model(x, lengths)
            probabilities = torch.softmax(logits, dim=1)

        true_probability = probabilities[
            0, self.true_label
        ].item()

        prediction = torch.argmax(
            probabilities, dim=1
        ).item()

        return true_probability, prediction

    def terminal_reward(self):
        if not self.selected_features:
            return -2.0, None

        _, prediction = self.get_prediction_probability()

        correct = prediction == self.true_label
        correctness_reward = 2.0 if correct else -2.0

        processed_ratio = (
            len(self.selected_features) / len(self.sequence)
        )

        efficiency_bonus = 0.8 * (1.0 - processed_ratio)

        return correctness_reward + efficiency_bonus, prediction

    def step(self, action):
        if self.done:
            raise RuntimeError(
                "Episode finished. Call reset() first."
            )

        action = int(action)

        if action not in (0, 1, 2, 3):
            raise ValueError("Action must be 0, 1, 2, or 3.")

        reward = 0.0
        prediction = None

        # ACTION 0: PROCESS
        if action == 0:
            current_feature = self.sequence[self.cursor]

            self.selected_features.append(
                current_feature.copy()
            )

            new_probability, prediction = (
                self.get_prediction_probability()
            )

            improvement = (
                new_probability - self.previous_probability
            )

            reward = (
                1.5 * improvement - self.process_cost
            )

            self.previous_probability = new_probability
            self.cursor += 1

        # ACTION 1: SKIP
        elif action == 1:
            reward = -self.skip_cost
            self.cursor += 1

        # ACTION 2: JUMP AHEAD
        elif action == 2:
            reward = -self.jump_cost

            self.cursor = min(
                self.cursor + self.jump_size,
                len(self.sequence)
            )

        # ACTION 3: STOP
        elif action == 3:
            terminal_reward, prediction = self.terminal_reward()
            reward += terminal_reward
            self.done = True

            return (
                self.get_observation(),
                reward,
                True,
                {
                    "prediction": prediction,
                    "processed_frames": len(self.selected_features),
                    "total_frames": len(self.sequence)
                }
            )

        # Automatic termination at end of sequence
        if self.cursor >= len(self.sequence):
            terminal_reward, prediction = self.terminal_reward()
            reward += terminal_reward
            self.done = True

        return (
            self.get_observation(),
            reward,
            self.done,
            {
                "prediction": prediction,
                "processed_frames": len(self.selected_features),
                "total_frames": len(self.sequence)
            }
        )
