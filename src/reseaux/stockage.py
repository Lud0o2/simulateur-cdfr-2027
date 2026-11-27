"""Persistance d'un ensemble de réseaux nommés."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .mlp import MOMENT_NAMES, Network


def _checked(array, shape, name):
    if array.shape != shape or array.dtype != np.float32 or not np.all(np.isfinite(array)):
        raise ValueError(f"Paramètres du réseau invalides : {name}.")
    return array


def _count(array, name):
    count = array.tolist()
    if array.shape != () or type(count) is not int or count < 0:
        raise ValueError(f"Compteur du réseau invalide : {name}.")
    return count


def save_ensemble(path, networks, *, extras=None):
    """Écrit les réseaux nommés et leurs compteurs dans un `.npz`, sans fichier partiel."""
    path = Path(path)
    arrays = {}
    for name, network in networks.items():
        arrays[f"{name}_layers"] = np.asarray(network.layers, dtype=np.int64)
        arrays[f"{name}_updates"] = np.asarray(network.updates, dtype=np.int64)
        for index, (weights, biases) in enumerate(zip(network.weights, network.biases)):
            arrays[f"{name}_w{index}"] = weights
            arrays[f"{name}_b{index}"] = biases
        for index, layer in enumerate(network.moments):
            for moment, value in zip(MOMENT_NAMES, layer):
                arrays[f"{name}_adam_{moment}_{index}"] = value
    arrays.update({} if extras is None else extras)
    file = NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False)
    temporary = Path(file.name)
    try:
        with file:
            np.savez(file, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_ensemble(path):
    """Relit les réseaux nommés et les tableaux annexes d'un `.npz`."""
    networks = {}
    extras = {}
    with np.load(path, allow_pickle=False) as data:
        names = [key[:-len("_layers")] for key in data.files if key.endswith("_layers")]
        if not names:
            raise ValueError("Aucun réseau dans le fichier.")
        used = set()
        for name in names:
            layers = data[f"{name}_layers"].tolist()
            if len(layers) < 2 or any(type(width) is not int or width < 1 for width in layers):
                raise ValueError(f"Couches du réseau invalides : {name}.")
            network = Network(np.random.default_rng(0), layers=tuple(layers))
            for index, (weights, biases) in enumerate(zip(network.weights, network.biases)):
                weights[:] = _checked(data[f"{name}_w{index}"], weights.shape, name)
                biases[:] = _checked(data[f"{name}_b{index}"], biases.shape, name)
                used.update((f"{name}_w{index}", f"{name}_b{index}"))
            for index, layer in enumerate(network.moments):
                for moment, value in zip(MOMENT_NAMES, layer):
                    key = f"{name}_adam_{moment}_{index}"
                    if key in data.files:
                        value[:] = _checked(data[key], value.shape, name)
                        used.add(key)
            network.updates = _count(data[f"{name}_updates"], name)
            used.update((f"{name}_layers", f"{name}_updates"))
            networks[name] = network
        extras = {key: data[key].copy() for key in data.files if key not in used}
    return networks, extras
