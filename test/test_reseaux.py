"""Tests du réseau générique, de la perte masquée et de l'ensemble sauvegardé."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from src.reseaux.mlp import Network
from src.reseaux.observation import INPUT_SIZE
from src.reseaux.stockage import load_ensemble, save_ensemble


class ReseauGeneriqueTest(TestCase):
    def test_layers_define_every_parameter(self):
        network = Network(np.random.default_rng(0), layers=(6, 3, 2))
        self.assertEqual([weights.shape for weights in network.weights], [(6, 3), (3, 2)])
        self.assertEqual([biases.shape for biases in network.biases], [(3,), (2,)])
        self.assertEqual(network.forward(np.ones((4, 6), dtype=np.float32)).shape, (4, 2))

    def test_single_output_keeps_the_scalar_prediction(self):
        network = Network(np.random.default_rng(0), layers=(5, 4, 1))
        rows = np.zeros((2, 5), dtype=np.float32)
        self.assertEqual(network.forward(rows).shape, (2, 1))
        self.assertEqual(network.predict(rows).shape, (2,))

    def test_degenerate_layers_are_rejected(self):
        for layers in ((4,), (4, 0, 2)):
            with self.assertRaises(ValueError):
                Network(np.random.default_rng(0), layers=layers)

    def test_training_copy_shares_nothing(self):
        network = Network(np.random.default_rng(0), layers=(5, 4, 3))
        copy = network._training_copy()
        self.assertEqual(copy.layers, network.layers)
        copy.weights[0][:] = 1
        self.assertFalse(np.any(network.weights[0] == 1))

    def test_mask_freezes_the_untouched_outputs(self):
        network = Network(np.random.default_rng(0), layers=(5, 3))
        network.weights[0][:] = 0
        network.biases[0][:] = 0
        inputs = np.arange(20, dtype=np.float32).reshape(4, 5) / 20
        targets = np.zeros((4, 3), dtype=np.float32)
        targets[:, 2] = 1
        mask = np.zeros((4, 3), dtype=np.float32)
        mask[:, 2] = 1
        network.train(inputs, targets, np.random.default_rng(1), mask=mask)
        self.assertTrue(np.all(network.weights[0][:, :2] == 0))
        self.assertTrue(np.all(network.biases[0][:2] == 0))
        self.assertTrue(np.any(network.weights[0][:, 2] != 0))

    def test_single_output_training_still_learns(self):
        rng = np.random.default_rng(3)
        inputs = rng.normal(size=(32, 5)).astype(np.float32)
        targets = rng.normal(size=32).astype(np.float32)
        network = Network(np.random.default_rng(0), layers=(5, 4, 1))
        before = float(np.mean((network.predict(inputs) - targets) ** 2))
        network.train(inputs, targets, np.random.default_rng(1))
        after = float(np.mean((network.predict(inputs) - targets) ** 2))
        self.assertLess(after, before)


class EnsembleTest(TestCase):
    def _networks(self):
        return {
            "principal": Network(np.random.default_rng(0), layers=(INPUT_SIZE, 16, 8, 3)),
            "prise": Network(np.random.default_rng(1), layers=(INPUT_SIZE, 16, 8, 14)),
            "depot": Network(np.random.default_rng(2), layers=(INPUT_SIZE, 16, 3, 12)),
        }

    def test_round_trip_keeps_every_parameter(self):
        networks = self._networks()
        for network in networks.values():
            network.updates = 7
        extras = {"experience": np.arange(12, dtype=np.float64).reshape(2, 6)}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "ensemble.npz"
            save_ensemble(path, networks, extras=extras)
            loaded, restored = load_ensemble(path)
        self.assertEqual(sorted(loaded), sorted(networks))
        for name, network in networks.items():
            self.assertEqual(loaded[name].layers, network.layers)
            self.assertEqual(loaded[name].updates, 7)
            for left, right in zip(loaded[name].weights, network.weights):
                np.testing.assert_array_equal(left, right)
            for left, right in zip(loaded[name].biases, network.biases):
                np.testing.assert_array_equal(left, right)
            for left, right in zip(loaded[name].moments, network.moments):
                for saved, read in zip(left, right):
                    np.testing.assert_array_equal(saved, read)
        np.testing.assert_array_equal(restored["experience"], extras["experience"])
        self.assertEqual(set(restored), {"experience"})

    def test_reloaded_networks_predict_the_same_values(self):
        networks = self._networks()
        rows = np.random.default_rng(4).normal(size=(6, INPUT_SIZE)).astype(np.float32)
        expected = {name: network.forward(rows) for name, network in networks.items()}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "ensemble.npz"
            save_ensemble(path, networks)
            loaded, _ = load_ensemble(path)
        for name, network in loaded.items():
            np.testing.assert_array_equal(network.forward(rows), expected[name])

    def test_save_leaves_no_temporary_file(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            save_ensemble(directory / "ensemble.npz", self._networks())
            self.assertEqual([item.name for item in directory.iterdir()], ["ensemble.npz"])

    def test_mismatched_shapes_are_rejected(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "ensemble.npz"
            np.savez(path, **{
                "principal_layers": np.asarray([4, 3], dtype=np.int64),
                "principal_updates": np.asarray(0, dtype=np.int64),
                "principal_w0": np.zeros((4, 2), dtype=np.float32),
                "principal_b0": np.zeros(3, dtype=np.float32),
            })
            with self.assertRaises(ValueError):
                load_ensemble(path)

    def test_wrong_dtype_is_rejected(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "ensemble.npz"
            np.savez(path, **{
                "principal_layers": np.asarray([4, 2], dtype=np.int64),
                "principal_updates": np.asarray(0, dtype=np.int64),
                "principal_w0": np.zeros((4, 2), dtype=np.float64),
                "principal_b0": np.zeros(2, dtype=np.float32),
            })
            with self.assertRaises(ValueError):
                load_ensemble(path)

    def test_file_without_network_is_rejected(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "ensemble.npz"
            np.savez(path, experience=np.zeros((1, 3), dtype=np.float32))
            with self.assertRaises(ValueError):
                load_ensemble(path)
