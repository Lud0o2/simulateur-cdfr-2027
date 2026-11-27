"""Réseau MLP NumPy avec Adam et perte masquée."""

from copy import copy

import numpy as np


BATCH_SIZE = 64
EPOCHS = 8
MAX_STEPS = 64
LEARNING_RATE = 0.002
LEARNING_RATE_FLOOR = 0.0002
LEARNING_RATE_HALVING = 200
ADAM_BETAS = (0.9, 0.999)
ADAM_EPSILON = 1e-8
MOMENT_NAMES = ("moment_w", "variance_w", "moment_b", "variance_b")


def _learning_rate(training_matches):
    # Un réseau déjà éprouvé bouge moins qu'une initialisation aléatoire.
    return max(LEARNING_RATE_FLOOR, LEARNING_RATE * 0.5 ** (max(0, training_matches) // LEARNING_RATE_HALVING))


class Network:
    def __init__(self, rng, layers):
        self.layers = tuple(layers)
        if len(self.layers) < 2 or min(self.layers) < 1:
            raise ValueError("Couches du réseau invalides.")
        self.weights = [rng.normal(0, (2 / size) ** 0.5, (size, width)).astype(np.float32)
                        for size, width in zip(self.layers, self.layers[1:])]
        self.biases = [np.zeros(width, dtype=np.float32) for width in self.layers[1:]]
        self.moments = [[np.zeros_like(weights), np.zeros_like(weights),
                         np.zeros_like(biases), np.zeros_like(biases)]
                        for weights, biases in zip(self.weights, self.biases)]
        self.updates = 0

    def _forward(self, inputs):
        values = [inputs]
        for index, (weights, biases) in enumerate(zip(self.weights, self.biases)):
            layer = values[-1] @ weights + biases
            values.append(np.maximum(layer, 0) if index < len(self.weights) - 1 else layer)
        return values

    def forward(self, inputs):
        """Sorties complètes, une colonne par sortie du réseau."""
        return self._forward(inputs)[-1]

    def predict(self, inputs):
        return self._forward(inputs)[-1][:, 0]


    def _learn(self, values, gradient, learning_rate):
        self.updates += 1
        first = 1 - ADAM_BETAS[0] ** self.updates
        second = 1 - ADAM_BETAS[1] ** self.updates
        for layer in reversed(range(len(self.weights))):
            weights = self.weights[layer]
            previous = (gradient @ weights.T) * (values[layer] > 0) if layer else None
            moment, variance, bias_moment, bias_variance = self.moments[layer]
            self._apply(weights, moment, variance, values[layer].T @ gradient, learning_rate, first, second)
            self._apply(self.biases[layer], bias_moment, bias_variance, gradient.sum(axis=0),
                        learning_rate, first, second)
            gradient = previous

    @staticmethod
    def _apply(parameter, moment, variance, gradient, learning_rate, first, second):
        # Adam normalise chaque paramètre par la moyenne et la variance de son gradient.
        moment *= ADAM_BETAS[0]
        moment += (1 - ADAM_BETAS[0]) * gradient
        variance *= ADAM_BETAS[1]
        variance += (1 - ADAM_BETAS[1]) * gradient * gradient
        parameter -= learning_rate * (moment / first) / (np.sqrt(variance / second) + ADAM_EPSILON)

    def train(self, inputs, targets, rng, *, learning_rate=LEARNING_RATE, mask=None):
        batch = min(BATCH_SIZE, len(inputs))
        # Un budget en époques évite de mémoriser un lot de quelques lignes.
        steps = max(1, min(MAX_STEPS, round(EPOCHS * len(inputs) / batch)))
        targets = np.asarray(targets, dtype=np.float32)
        if targets.ndim == 1:
            targets = targets[:, None]
        for _ in range(steps):
            sample = rng.integers(len(inputs), size=batch)
            values = self._forward(inputs[sample])
            error = 2 * (values[-1] - targets[sample])
            if mask is not None:
                # Seules les sorties jouées portent une cible, les autres gardent un gradient nul.
                error = error * np.asarray(mask[sample], dtype=np.float32)
            self._learn(values, error / len(sample), learning_rate)

    def _training_copy(self):
        candidate = copy(self)
        candidate.weights = [weights.copy() for weights in self.weights]
        candidate.biases = [biases.copy() for biases in self.biases]
        candidate.moments = [[values.copy() for values in layer] for layer in self.moments]
        return candidate
