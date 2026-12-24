"""Compact local tabular Transformers and participant-grouped epoch selection."""

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from torch import nn

from .evaluation import primary_score
from .threshold_optimisation import Scores


class ModalityAttention(nn.Module):
    """Project each sensor group into its own token and pool their attention outputs."""

    def __init__(self, groups: tuple[tuple[int, ...], ...], valence: bool, spec: dict):
        super().__init__()
        width = spec["width"]
        self.groups = groups
        self.projections = nn.ModuleList(nn.Linear(len(columns), width) for columns in groups)
        self.valence = nn.Embedding(2, width) if valence else None
        self.modality_embedding = nn.Parameter(torch.empty(len(groups) + int(valence), width))
        nn.init.normal_(self.modality_embedding, std=.02)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(width, spec["heads"], 2 * width, dropout=spec["dropout"],
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(spec["depth"])
        )
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Dropout(spec["dropout"]), nn.Linear(width, 2))

    def forward(self, x):
        tokens = [projection(x[:, columns]) for columns, projection in zip(self.groups, self.projections, strict=True)]
        if self.valence is not None:
            tokens.append(self.valence(x[:, -1].long()))
        features = torch.stack(tokens, dim=1) + self.modality_embedding
        for layer in self.layers:
            features = layer(features)
        return self.head(features.mean(dim=1))


class FeatureTokenizerTransformer(nn.Module):
    """Use the authors' released FT-Transformer with the binary Valence category."""

    def __init__(self, n_sensors: int, valence: bool, spec: dict):
        super().__init__()
        from rtdl_revisiting_models import FTTransformer

        self.n_sensors = n_sensors
        self.valence = valence
        self.core = FTTransformer(
            n_cont_features=n_sensors, cat_cardinalities=[2] if valence else [], d_out=2,
            n_blocks=spec["depth"], d_block=spec["width"], attention_n_heads=spec["heads"],
            attention_dropout=spec["dropout"], ffn_d_hidden=None, ffn_d_hidden_multiplier=2,
            ffn_dropout=spec["dropout"], residual_dropout=0.0,
        )

    def forward(self, x):
        numeric = x[:, :self.n_sensors]
        bit = x[:, self.n_sensors:].long() if self.valence else None
        return self.core(numeric, bit)


def epoch_partition(participants: np.ndarray, parent_train: tuple[int, ...], blocks) -> tuple[np.ndarray, np.ndarray, str]:
    """Choose the first complete saved block strictly within the parent training split."""
    if set(participants) != set(parent_train):
        raise ValueError("Epoch selection may only see rows belonging to the parent training partition.")
    fit_people = set(parent_train)
    for block in blocks:
        if set(block.held_out) < fit_people:
            stop = np.isin(participants, block.held_out)
            return np.flatnonzero(~stop), np.flatnonzero(stop), block.name
    raise ValueError("A complete participant block for epoch validation is unavailable.")


def train_transform(train: np.ndarray, query: np.ndarray, n_sensors: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit sensor transforms on the given fit rows and preserve the optional binary bit."""
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    x_train = imputer.fit_transform(train[:, :n_sensors])
    x_query = imputer.transform(query[:, :n_sensors])
    scaler = StandardScaler()
    x_train, x_query = scaler.fit_transform(x_train), scaler.transform(x_query)
    if train.shape[1] != n_sensors:
        x_train = np.column_stack((x_train, train[:, -1]))
        x_query = np.column_stack((x_query, query[:, -1]))
    return torch.tensor(x_train, dtype=torch.float32), torch.tensor(x_query, dtype=torch.float32)


@dataclass
class NeuralFit:
    model: nn.Module
    optimiser: torch.optim.AdamW
    criterion: nn.CrossEntropyLoss
    generator: torch.Generator
    batch_size: int

    def step(self, x, y):
        self.model.train()
        for index in torch.randperm(len(y), generator=self.generator).split(self.batch_size):
            self.optimiser.zero_grad(set_to_none=True)
            loss = self.criterion(self.model(x[index]), y[index])
            if not torch.isfinite(loss).item():
                raise ValueError("Nonfinite neural training loss.")
            loss.backward()
            self.optimiser.step()

    def probabilities(self, x):
        self.model.eval()
        with torch.no_grad():
            return self.model(x).softmax(dim=1).numpy()[:, 1]


def _trainer(spec, groups, included_valence, labels, seed):
    torch.manual_seed(seed)
    if spec["family"] == "TFM03":
        model = ModalityAttention(groups, included_valence, spec)
        parameters = model.parameters()
    else:
        model = FeatureTokenizerTransformer(sum(map(len, groups)), included_valence, spec)
        parameters = model.core.make_parameter_groups()
    counts = np.bincount(labels, minlength=2)
    if len(counts) != 2 or not counts.all():
        raise ValueError("Both empathy classes are required in a neural fitting partition.")
    weights = torch.tensor(len(labels) / (2 * counts), dtype=torch.float32) if spec["balancing"] == "class_weight" else None
    return NeuralFit(model, torch.optim.AdamW(parameters, lr=spec["learning_rate"], weight_decay=spec["weight_decay"]),
                     nn.CrossEntropyLoss(weight=weights), torch.Generator().manual_seed(seed), spec["batch_size"])


def neural_scores(part, candidate, groups, epoch_rows, options, seed) -> tuple[Scores, dict]:
    """Select an epoch on an extra grouped split, then refit on the parent training rows."""
    training, stopping, block_name = epoch_rows
    sensors = sum(map(len, groups))
    included_valence = part.train_x.shape[1] == sensors + 1
    fit_x, stop_x = train_transform(part.train_x[training], part.train_x[stopping], sensors)
    fit_y = part.train_y[training]
    stop_y = part.train_y[stopping]
    trainer = _trainer(candidate, groups, included_valence, fit_y, seed)
    fit_y = torch.as_tensor(fit_y, dtype=torch.long)
    history = []
    best, best_epoch = -1, 0
    for epoch in range(1, options["max_epochs"] + 1):
        trainer.step(fit_x, fit_y)
        value = primary_score("binary", stop_y, (trainer.probabilities(stop_x) > .5).astype(int), 2)
        if value is None:
            raise ValueError("Grouped early stopping requires both classes in the saved block.")
        history.append(value)
        if value > best + 1e-12:
            best, best_epoch = value, epoch
        if epoch >= options["minimum_epochs_evaluated"] and epoch - best_epoch >= options["patience"]:
            break
    train, held = train_transform(part.train_x, part.held_x, sensors)
    trainer = _trainer(candidate, groups, included_valence, part.train_y, seed)
    labels = torch.as_tensor(part.train_y, dtype=torch.long)
    for _ in range(best_epoch):
        trainer.step(train, labels)
    probability = trainer.probabilities(held)
    if not np.isfinite(probability).all():
        raise ValueError("Nonfinite neural prediction probabilities.")
    details = {"epoch_validation_block": block_name, "epoch_fit_rows": len(training), "epoch_validation_rows": len(stopping),
               "selected_epochs": best_epoch, "epoch_balanced_accuracy": history,
               "trainable_parameters": sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)}
    return Scores(part.held_y, (probability > .5).astype(int), probability), details
