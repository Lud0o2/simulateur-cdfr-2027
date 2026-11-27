"""Politique neuronale à trois têtes, sans candidat à classer."""

from copy import copy
from dataclasses import dataclass
from math import pi
from pathlib import Path

import numpy as np

from .mlp import Network
from .observation import (
    CUP_COUNT, DROP, DROP_OUTPUTS, GO_HOME, INPUT_SIZE, MAIN_OUTPUTS, PILE_COUNT, TAKE, TAKE_OUTPUTS,
    ZONE_COUNT, masks, observation,
)
from .stockage import load_ensemble, save_ensemble


OFFSET_LIMIT_MM = 360.0
OFFSET_LIMIT_RAD = 2 * pi
OUTPUTS = {"principal": MAIN_OUTPUTS, "prise": TAKE_OUTPUTS, "depot": DROP_OUTPUTS}
HEAD_LAYERS = {"principal": (INPUT_SIZE, 16, 8, MAIN_OUTPUTS),
          "prise": (INPUT_SIZE, 16, 8, TAKE_OUTPUTS),
          "depot": (INPUT_SIZE, 16, 8, DROP_OUTPUTS)}
EXAMPLE_WIDTH = 7 + INPUT_SIZE
EXPERIENCE_WIDTH = 4 + EXAMPLE_WIDTH


@dataclass(frozen=True)
class Decision:
    action: int
    pile: int | None = None
    cup: int | None = None
    zone: int | None = None
    offset_x: float = 0.0
    offset_y: float = 0.0
    offset_angle: float = 0.0


def _ranked(values, allowed):
    ranked = np.argsort(-np.where(allowed, values, -np.inf), kind="stable")
    return tuple(int(index) for index in ranked if allowed[index])


def _pairs(primary, secondary, primary_allowed, secondary_allowed):
    """Couples (index principal, index secondaire) du plus prometteur au moins bon."""
    pairs = [(row, column) for row in _ranked(primary, primary_allowed)
             for column in _ranked(secondary, secondary_allowed)]
    pairs.sort(key=lambda pair: -(primary[pair[0]] + secondary[pair[1]]))
    return pairs


def pack(example):
    """Ligne d'expérience : action, cible, ventouse, offsets, récompense puis l'observation."""
    row, decision, reward = example
    target = decision.zone if decision.action == DROP else decision.pile
    values = (decision.action, -1 if target is None else target, decision.cup or 0,
              decision.offset_x, decision.offset_y, decision.offset_angle, reward)
    return np.concatenate((np.asarray(values, dtype=np.float32), row))


def unpack(line):
    """Relit une ligne d'expérience en (observation, décision, récompense)."""
    action, target, cup = int(line[0]), int(line[1]), int(line[2])
    offsets = (float(line[3]), float(line[4]), float(line[5]))
    if action == GO_HOME:
        decision = Decision(GO_HOME)
    elif action == TAKE:
        decision = Decision(TAKE, pile=target, cup=cup)
    else:
        decision = Decision(DROP, zone=target, cup=cup, offset_x=offsets[0], offset_y=offsets[1],
                            offset_angle=offsets[2])
    return line[7:].astype(np.float32), decision, float(line[6])


class Modele:
    """Les trois réseaux d'une politique, leur mémoire et leur compteur de matchs."""

    def __init__(self, networks, *, training_matches=0, experience=None):
        self.networks = dict(networks)
        self.training_matches = training_matches
        self.experience = {} if experience is None else dict(experience)

    @classmethod
    def initialiser(cls, rng, *, layers=None):
        layers = HEAD_LAYERS if layers is None else layers
        return cls({name: Network(rng, layers=layers[name]) for name in OUTPUTS})

    def _for_simulation(self):
        if not self.experience:
            return self
        model = copy(self)
        model.experience = {}
        return model

    def _training_copy(self):
        model = copy(self)
        model.networks = {name: network._training_copy() for name, network in self.networks.items()}
        return model

    def train(self, examples, rng, *, learning_rate):
        """Apprend chaque tête sur les seules décisions qu'elle a produites."""
        rows = np.asarray([row for row, _, _ in examples], dtype=np.float32)
        targets = {name: np.zeros((len(examples), width), dtype=np.float32)
                   for name, width in OUTPUTS.items()}
        masks = {name: np.zeros_like(values) for name, values in targets.items()}
        used = {name: [] for name in OUTPUTS}
        for index, (_, decision, reward) in enumerate(examples):
            used["principal"].append(index)
            targets["principal"][index, decision.action] = reward
            masks["principal"][index, decision.action] = 1
            if decision.action == TAKE:
                used["prise"].append(index)
                for column in (decision.pile, PILE_COUNT + decision.cup - 1):
                    targets["prise"][index, column] = reward
                    masks["prise"][index, column] = 1
            elif decision.action == DROP:
                used["depot"].append(index)
                for column in (decision.zone, ZONE_COUNT + decision.cup - 1):
                    targets["depot"][index, column] = reward
                    masks["depot"][index, column] = 1
                offsets = (decision.offset_x / OFFSET_LIMIT_MM, decision.offset_y / OFFSET_LIMIT_MM,
                           decision.offset_angle / OFFSET_LIMIT_RAD)
                targets["depot"][index, ZONE_COUNT + CUP_COUNT:] = offsets
                masks["depot"][index, ZONE_COUNT + CUP_COUNT:] = 1
        for name, indexes in used.items():
            if indexes:
                self.networks[name].train(rows[indexes], targets[name][indexes], rng,
                                          learning_rate=learning_rate, mask=masks[name][indexes])

    def save(self, path):
        path = Path(path)
        experience = [np.column_stack((np.broadcast_to((*opening, *rank), (len(rows), 4)), rows))
                      .astype(np.float32)
                      for opening, (rank, rows) in self.experience.items()]
        save_ensemble(path, self.networks, extras={
            "experience": np.concatenate(experience) if experience
            else np.empty((0, EXPERIENCE_WIDTH), dtype=np.float32),
            "training_matches": np.asarray(self.training_matches, dtype=np.int64),
        })

    @classmethod
    def load(cls, path):
        networks, extras = load_ensemble(path)
        if set(networks) != set(OUTPUTS):
            raise ValueError("Réseaux du modèle incomplets.")
        for name, width in OUTPUTS.items():
            if networks[name].layers[0] != INPUT_SIZE or networks[name].layers[-1] != width:
                raise ValueError(f"Sorties du réseau invalides : {name}.")
        model = cls(networks)
        rows = extras.get("experience")
        if rows is not None:
            if (rows.ndim != 2 or rows.shape[1] != EXPERIENCE_WIDTH
                    or not np.all(np.isfinite(rows))
                    or not np.all((rows[:, :2] == np.trunc(rows[:, :2]))
                                  & (rows[:, :2] >= -1) & (rows[:, :2] < PILE_COUNT))):
                raise ValueError("Mémoire d’entraînement invalide.")
            for opening in np.unique(rows[:, :2], axis=0):
                group = rows[np.all(rows[:, :2] == opening, axis=1)]
                model.experience[tuple(map(int, opening))] = (tuple(group[0, 2:4]),
                                                              group[:, 4:].copy())
        count = extras.get("training_matches")
        if count is not None:
            value = count.tolist()
            if count.shape != () or type(value) is not int or value < 0:
                raise ValueError("Compteur d’entraînement invalide.")
            model.training_matches = value
        return model


class PolitiqueReseau:
    """Choisit l'action, puis ses paramètres, à partir de la seule observation."""

    def __init__(self, model, *, rng=None, warmup=False, resume=False, random_match=False,
                 record=False):
        self.model = model
        self.networks = model.networks
        self.rng = rng
        self.warmup = warmup
        self.resume = resume
        self.random_match = random_match
        self.record = record
        self.history = []
        self.opening = []
        self.row = None
        self.score = 0

    def alternatives(self, simulation, held):
        """Décisions autorisées, de la plus prometteuse à la moins bonne."""
        allowed = masks(simulation, held)
        self.row, self.score = observation(simulation, held), simulation.score
        decisions = []
        for action in _ranked(self.networks["principal"].forward(self.row[None, :])[0], allowed.main):
            if action == GO_HOME:
                decisions.append(Decision(GO_HOME))
            elif action == TAKE:
                values = self.networks["prise"].forward(self.row[None, :])[0]
                for pile, cup in _pairs(values[:PILE_COUNT], values[PILE_COUNT:],
                                        allowed.take[:PILE_COUNT], allowed.take[PILE_COUNT:]):
                    decisions.append(Decision(TAKE, pile=pile, cup=cup + 1))
            else:
                values = self.networks["depot"].forward(self.row[None, :])[0]
                limits = (OFFSET_LIMIT_MM, OFFSET_LIMIT_MM, OFFSET_LIMIT_RAD)
                offsets = tuple(float(np.clip(value, -1, 1)) * limit
                                for value, limit in zip(values[ZONE_COUNT + CUP_COUNT:], limits))
                for zone, cup in _pairs(values[:ZONE_COUNT], values[ZONE_COUNT:ZONE_COUNT + CUP_COUNT],
                                        allowed.drop[:ZONE_COUNT], allowed.drop[ZONE_COUNT:ZONE_COUNT + CUP_COUNT]):
                    decisions.append(Decision(DROP, cup=cup + 1, zone=zone, offset_x=offsets[0],
                                              offset_y=offsets[1], offset_angle=offsets[2]))
        return self._explored(decisions)

    def observe(self, decision):
        if not self.record:
            return
        self.history.append((self.row, self.score, decision))
        if decision.action == TAKE and len(self.opening) < 2:
            self.opening.append(decision.pile)

    def _explored(self, decisions):
        if self.rng is None or len(decisions) < 2:
            return tuple(decisions)
        if self.random_match or self.warmup:
            return self._shuffled(decisions)
        if self.resume:
            if self.rng.random() < 0.30:
                alternate = 1 + int(self.rng.integers(min(4, len(decisions) - 1)))
                decisions[0], decisions[alternate] = decisions[alternate], decisions[0]
            return tuple(decisions)
        if self.rng.random() < 0.25:
            return self._shuffled(decisions)
        return tuple(decisions)

    def _shuffled(self, decisions):
        return tuple(decisions[index] for index in self.rng.permutation(len(decisions)))
