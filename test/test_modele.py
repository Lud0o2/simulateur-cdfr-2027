"""Tests du modèle à trois têtes : cibles, mémoire et sérialisation."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from src.reseaux.mlp import Network
from src.reseaux.observation import (
    CUP_COUNT, DROP, DROP_OUTPUTS, GO_HOME, INPUT_SIZE, PILE_COUNT, TAKE, TAKE_OUTPUTS, ZONE_COUNT,
)
from src.reseaux.politique import (
    EXAMPLE_WIDTH, HEAD_LAYERS, OFFSET_LIMIT_MM, OFFSET_LIMIT_RAD, Decision, Modele, pack, unpack,
)
from src.reseaux.stockage import save_ensemble


def _example(action, reward, *, seed=0, **decision):
    row = np.random.default_rng(seed).normal(size=INPUT_SIZE).astype(np.float32)
    return row, Decision(action, **decision), reward


def _zeroed(model):
    for network in model.networks.values():
        for weights in network.weights:
            weights[:] = 0
        for biases in network.biases:
            biases[:] = 0
    return model


class PackTest(TestCase):
    def test_line_round_trips_every_action(self):
        examples = (
            _example(TAKE, 1.5, pile=3, cup=2),
            _example(DROP, -2.0, zone=1, cup=4, offset_x=120.0, offset_y=-40.0, offset_angle=1.0),
            _example(GO_HOME, 3.0),
        )
        for row, decision, reward in examples:
            line = pack((row, decision, reward))
            self.assertEqual(line.shape, (EXAMPLE_WIDTH,))
            read, restored, value = unpack(line)
            np.testing.assert_allclose(read, row)
            self.assertEqual(restored, decision)
            self.assertAlmostEqual(value, reward)


class ModeleTrainTest(TestCase):
    def _calls(self, *examples):
        model = _zeroed(Modele.initialiser(np.random.default_rng(0)))
        with patch.object(Network, "train") as train:
            model.train(list(examples), np.random.default_rng(1), learning_rate=0.01)
        return train.call_args_list

    def test_take_example_only_feeds_the_main_and_take_heads(self):
        calls = self._calls(_example(TAKE, 4.0, pile=3, cup=2))
        self.assertEqual([call.args[0].shape[0] for call in calls], [1, 1])
        principal, prise = calls
        self.assertEqual(principal.args[1][0, TAKE], 4.0)
        self.assertEqual(principal.kwargs["mask"][0].tolist(), [1.0, 0.0, 0.0])
        self.assertEqual(prise.args[1][0, 3], 4.0)
        self.assertEqual(prise.args[1][0, PILE_COUNT + 1], 4.0)
        self.assertEqual(int(prise.kwargs["mask"][0].sum()), 2)

    def test_drop_example_teaches_the_zone_the_cup_and_the_offsets(self):
        example = _example(DROP, 5.0, zone=1, cup=3, offset_x=OFFSET_LIMIT_MM,
                           offset_y=-OFFSET_LIMIT_MM / 2, offset_angle=OFFSET_LIMIT_RAD / 4)
        calls = self._calls(example)
        self.assertEqual([call.args[0].shape[0] for call in calls], [1, 1])
        principal, depot = calls
        self.assertEqual(principal.args[1][0, DROP], 5.0)
        self.assertEqual(depot.args[1][0, 1], 5.0)
        self.assertEqual(depot.args[1][0, ZONE_COUNT + 2], 5.0)
        np.testing.assert_allclose(depot.args[1][0, ZONE_COUNT + CUP_COUNT:], [1.0, -0.5, 0.25])
        self.assertEqual(int(depot.kwargs["mask"][0].sum()), 5)

    def test_go_home_only_trains_the_main_head(self):
        calls = self._calls(_example(GO_HOME, 2.0))
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].args[1][0, GO_HOME], 2.0)

    def test_masked_outputs_do_not_move(self):
        model = Modele.initialiser(np.random.default_rng(0))
        for network in model.networks.values():
            network.weights[-1][:] = 0
            network.biases[-1][:] = 0
        model.train([_example(TAKE, 1.0, pile=0, cup=1)], np.random.default_rng(1), learning_rate=0.01)
        principal = model.networks["principal"].weights[-1]
        self.assertTrue(np.all(principal[:, [DROP, GO_HOME]] == 0))
        self.assertTrue(np.any(principal[:, TAKE] != 0))
        prise = model.networks["prise"].weights[-1]
        self.assertTrue(np.all(prise[:, 2:PILE_COUNT] == 0))
        self.assertTrue(np.all(model.networks["depot"].weights[-1] == 0))


class ModelePersistanceTest(TestCase):
    def test_memory_and_counter_round_trip(self):
        model = Modele.initialiser(np.random.default_rng(0))
        rows = np.asarray([pack(_example(TAKE, 2.0, pile=1, cup=1))], dtype=np.float32)
        model.experience[(1, 0)] = ((42, -25.0), rows)
        model.training_matches = 8
        with TemporaryDirectory() as folder:
            path = Path(folder) / "modele.npz"
            model.save(path)
            loaded = Modele.load(path)
        self.assertEqual(loaded.training_matches, 8)
        rank, restored = loaded.experience[1, 0]
        self.assertEqual(rank, (42, -25.0))
        np.testing.assert_array_equal(restored, rows)
        for name, network in model.networks.items():
            for left, right in zip(network.weights, loaded.networks[name].weights):
                np.testing.assert_array_equal(left, right)

    def test_empty_memory_is_written_as_an_empty_table(self):
        model = Modele.initialiser(np.random.default_rng(0))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "modele.npz"
            model.save(path)
            loaded = Modele.load(path)
        self.assertEqual(loaded.experience, {})
        self.assertEqual(loaded.training_matches, 0)

    def test_invalid_memory_is_rejected(self):
        model = Modele.initialiser(np.random.default_rng(0))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "modele.npz"
            save_ensemble(path, model.networks, extras={"experience": np.zeros((1, 5), dtype=np.float32)})
            with self.assertRaises(ValueError):
                Modele.load(path)

    def test_wrong_head_width_is_rejected(self):
        networks = {"principal": Network(np.random.default_rng(0), layers=(INPUT_SIZE, 3)),
                    "prise": Network(np.random.default_rng(0), layers=(INPUT_SIZE, 3)),
                    "depot": Network(np.random.default_rng(0), layers=(INPUT_SIZE, DROP_OUTPUTS))}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "modele.npz"
            save_ensemble(path, networks)
            with self.assertRaises(ValueError):
                Modele.load(path)

    def test_layers_match_the_registered_heads(self):
        self.assertEqual(HEAD_LAYERS["principal"][0], INPUT_SIZE)
        self.assertEqual(HEAD_LAYERS["principal"][-1], 3)
        self.assertEqual(HEAD_LAYERS["prise"][-1], TAKE_OUTPUTS)
        self.assertEqual(HEAD_LAYERS["depot"][-1], DROP_OUTPUTS)


class ModeleCopieTest(TestCase):
    def test_training_copy_is_independent(self):
        model = Modele.initialiser(np.random.default_rng(0))
        model.training_matches = 3
        copy = model._training_copy()
        self.assertEqual(copy.training_matches, 3)
        copy.networks["principal"].weights[0][:] = 1
        self.assertFalse(np.any(model.networks["principal"].weights[0] == 1))

    def test_simulation_copy_only_drops_the_memory(self):
        model = Modele.initialiser(np.random.default_rng(0))
        self.assertIs(model._for_simulation(), model)
        model.experience[(0, 1)] = ((1, -1.0), np.zeros((1, EXAMPLE_WIDTH), dtype=np.float32))
        copy = model._for_simulation()
        self.assertEqual(copy.experience, {})
        self.assertIs(copy.networks, model.networks)
