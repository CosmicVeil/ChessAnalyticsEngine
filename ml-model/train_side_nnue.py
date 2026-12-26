"""Train the per-side NNUE: the same network, fed one player's moves only.

The network is ``NNUENetwork`` from the per-game model. Its inputs differ (see
``side_features.accumulator_inputs``): each move adds its *residual*, played
minus expected, instead of one-hot buckets of the raw position. They are still
sums over moves, so the accumulator can still be updated one move at a time.
The per-game model needs ``transition_lag=2`` to skip the opponent's move; here
there are no opponent moves, so the previous row is the player's own.

Trains on ``side_examples.py`` plus simulated help (``side_example_trials.train_kept``).

Writes ``models/side_nnue.pt`` and ``models/side_scores_nnue.csv``. This process
must never import XGBoost (``compare_engines.py`` explains why).

Usage (from ml-model/):
    ../.venv/bin/python train_side_nnue.py
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from model_artifacts import model_artifact_path
from nnue_model import NNUENetwork
from side_example_trials import train_kept
from side_examples import SideExamples
from side_features import ExpectedPlay, side_inputs
from side_training import THREADS, fit_expected_play, side_scores_path


MODEL_FILENAME = "side_nnue.pt"
MODEL_FORMAT = "chess-side-nnue"


@dataclass(frozen=True)
class SideNNUEConfig:
    seeds: int = 4
    accumulator_size: int = 128
    hidden_size: int = 32
    dropout: float = 0.5
    learning_rate: float = 1e-3
    weight_decay: float = 5e-2
    batch_size: int = 1024
    # Fixed, not tuned per fold, so no test fold ever picks its own epoch count.
    epochs: int = 12


def train_network(inputs, labels, weights, config: SideNNUEConfig, seed: int) -> NNUENetwork:
    torch.manual_seed(seed)
    accumulator, dense = inputs
    network = NNUENetwork(accumulator.shape[1], dense.shape[1], config.accumulator_size,
                          config.hidden_size, config.dropout)
    optimizer = torch.optim.AdamW(network.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config.epochs)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    # Weights are used to *draw* sides, not to scale the loss: a bot side can
    # weigh many times more than another, and such steps would be unstable.
    chances = torch.as_tensor(weights / weights.sum(), dtype=torch.float64)
    network.train()
    for _ in range(config.epochs):
        drawn = torch.multinomial(chances, len(labels), replacement=True)
        for batch in drawn.split(config.batch_size):
            optimizer.zero_grad()
            loss_fn(network(accumulator[batch], dense[batch]).squeeze(1),
                    labels[batch]).mean().backward()
            optimizer.step()
        scheduler.step()
    return network.eval()


@dataclass
class SideNNUE:
    expected: ExpectedPlay
    dense_mean: np.ndarray
    dense_std: np.ndarray
    members: list[NNUENetwork]
    config: SideNNUEConfig = SideNNUEConfig()

    @classmethod
    def fit(cls, examples: SideExamples, weights: np.ndarray,
            config: SideNNUEConfig = SideNNUEConfig()) -> "SideNNUE":
        expected = fit_expected_play(examples, weights)
        inputs = side_inputs(expected, examples.moves, len(examples.sides))
        dense = inputs.summary.to_numpy()
        std = dense.std(axis=0)
        model = cls(expected, dense.mean(axis=0), np.where(std == 0, 1, std), [], config)
        tensors = model._tensors(inputs)
        labels = torch.from_numpy(examples.labels)
        model.members = [
            train_network(tensors, labels, weights, config, seed) for seed in range(config.seeds)
        ]
        return model

    def _tensors(self, inputs) -> tuple[torch.Tensor, torch.Tensor]:
        dense = (inputs.summary.to_numpy() - self.dense_mean) / self.dense_std
        return torch.from_numpy(inputs.accumulator), torch.from_numpy(dense.astype("float32"))

    def score(self, examples: SideExamples) -> np.ndarray:
        tensors = self._tensors(side_inputs(self.expected, examples.moves, len(examples.sides)))
        with torch.inference_mode():
            logits = torch.stack([member(*tensors) for member in self.members])
            return torch.sigmoid(logits.mean(dim=0)).reshape(-1).numpy()

    def save(self) -> None:
        torch.save({
            "format": MODEL_FORMAT,
            "expected": self.expected.to_dict(),
            "dense_mean": self.dense_mean.tolist(),
            "dense_std": self.dense_std.tolist(),
            "config": vars(self.config),
            "sparse_size": self.members[0].accumulator.in_features,
            "members": [member.state_dict() for member in self.members],
        }, model_artifact_path(MODEL_FILENAME))

    @classmethod
    def load(cls, folder: Path | None = None) -> "SideNNUE":
        path = folder / MODEL_FILENAME if folder else model_artifact_path(MODEL_FILENAME)
        stored = torch.load(path, map_location="cpu")
        if stored.get("format") != MODEL_FORMAT:
            raise ValueError(f"format: expected {MODEL_FORMAT!r}")
        config = SideNNUEConfig(**stored["config"])
        members = []
        for state in stored["members"]:
            network = NNUENetwork(stored["sparse_size"], len(stored["dense_mean"]),
                                  config.accumulator_size, config.hidden_size, config.dropout)
            network.load_state_dict(state)
            members.append(network.eval())
        return cls(ExpectedPlay.from_dict(stored["expected"]), np.array(stored["dense_mean"]),
                   np.array(stored["dense_std"]), members, config)


def main() -> None:
    torch.set_num_threads(THREADS)
    print("Training the per-side NNUE model...", flush=True)
    scores, final = train_kept(SideNNUE.fit, SideNNUE.score)
    scores.to_csv(side_scores_path("nnue"), index=False)
    final.save()
    print(f"Saved {MODEL_FILENAME} and scores of {len(scores)} sides")


if __name__ == "__main__":
    main()
