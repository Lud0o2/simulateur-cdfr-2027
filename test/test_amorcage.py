"""Tests des situations d'amorçage et de l'apprentissage de la tête principale."""

from unittest import TestCase

import numpy as np

from src.deroulement.runner import play_match
from src.physique.moteur import Simulation
from src.reseaux.amorcage import (
    SITUATIONS, amorcer, entrainer_principal, etiquette, exemples, justesse, situation_depot,
    situation_prise, situation_retour,
)
from src.reseaux.observation import DROP, GO_HOME, INPUT_SIZE, MAIN_OUTPUTS, TAKE
from src.reseaux.politique import Modele, PolitiqueReseau


CUPS = 6
FREE_PILES = 77


class SituationTest(TestCase):
    def test_prise_keeps_a_free_cup_and_a_pickable_pile(self):
        for seed in range(5):
            row, action = situation_prise(np.random.default_rng(seed))
            self.assertEqual(action, TAKE)
            self.assertLess(float(row[CUPS]), 1.0)
            self.assertGreater(float(row[FREE_PILES]), 0.0)

    def test_depot_always_holds_at_least_one_pile(self):
        rng = np.random.default_rng(0)
        loads = [float(situation_depot(rng)[0][CUPS]) for _ in range(20)]
        self.assertTrue(all(load > 0.0 for load in loads))
        self.assertIn(1.0, loads)

    def test_labels_follow_the_load_and_the_pickable_piles(self):
        self.assertEqual(etiquette(0, 1), TAKE)
        self.assertEqual(etiquette(2, 1), TAKE)
        self.assertEqual(etiquette(4, 3), DROP)
        self.assertEqual(etiquette(2, 0), DROP)
        self.assertEqual(etiquette(0, 0), GO_HOME)

    def test_retour_leaves_no_pile_outside_a_zone(self):
        for seed in range(5):
            row, action = situation_retour(np.random.default_rng(seed))
            self.assertEqual(action, GO_HOME)
            self.assertEqual(float(row[CUPS]), 0.0)
            self.assertEqual(float(row[FREE_PILES]), 0.0)

    def test_every_situation_is_finite_and_inside_the_table(self):
        rng = np.random.default_rng(3)
        for situation in SITUATIONS:
            row, _ = situation(rng)
            self.assertEqual(row.shape, (INPUT_SIZE,))
            self.assertEqual(row.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(row)))
            self.assertGreaterEqual(float(row[0]), 0.0)
            self.assertLessEqual(float(row[0]), 1.0)
            self.assertGreaterEqual(float(row[1]), 0.0)
            self.assertLessEqual(float(row[1]), 1.0)

    def test_examples_are_balanced_and_shuffled(self):
        rows, actions = exemples(30, seed=4)
        self.assertEqual(rows.shape, (30, INPUT_SIZE))
        self.assertEqual(np.bincount(actions, minlength=MAIN_OUTPUTS).tolist(), [10, 10, 10])
        self.assertNotEqual(actions.tolist(), sorted(actions.tolist()))

    def test_examples_are_reproducible(self):
        first = exemples(6, seed=11)
        second = exemples(6, seed=11)
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])


class PoseTest(TestCase):
    def test_place_robot_sets_the_pose(self):
        simulation = Simulation()
        simulation.place_robot(1200, 700, 1.1)
        self.assertEqual(simulation.position, (1200, 700))
        self.assertAlmostEqual(simulation.heading, 1.1)
        self.assertFalse(simulation.moving)

    def test_place_robot_rejects_unknown_and_moving_poses(self):
        simulation = Simulation()
        with self.assertRaises(ValueError):
            simulation.place_robot(1200, 700, float("nan"))
        simulation.move_to(1200, 700)
        with self.assertRaises(ValueError):
            simulation.place_robot(800, 800, 0.0)


class AmorcageTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.history = amorcer(examples=1500, seed=1)

    def test_pretraining_reaches_a_perfect_score(self):
        self.assertEqual(self.history[-1], 1.0)

    def test_amorce_resumes_from_a_given_model(self):
        model = Modele.initialiser(np.random.default_rng(0))
        resumed, history = amorcer(model=model, examples=120, validation=60, seed=5, max_passes=32)
        self.assertIs(resumed, model)
        self.assertGreaterEqual(max(history), 0.6)

    def test_answers_hold_on_new_situations(self):
        rows, actions = exemples(300, seed=2026)
        self.assertGreaterEqual(justesse(self.model, rows, actions), 0.99)

    def test_each_case_is_answered(self):
        rng = np.random.default_rng(77)
        for situation, expected in zip(SITUATIONS, (TAKE, DROP, GO_HOME), strict=True):
            row, _ = situation(rng)
            prediction = int(np.argmax(self.model.networks["principal"].forward(row[None, :])[0]))
            self.assertEqual(prediction, expected)

    def test_training_only_touches_the_principal_head(self):
        model = Modele.initialiser(np.random.default_rng(0))
        before = {name: [weights.copy() for weights in network.weights]
                  for name, network in model.networks.items()}
        rows, actions = exemples(6, seed=2)
        entrainer_principal(model, rows, actions, np.random.default_rng(3), passes=1)
        for name in ("prise", "depot"):
            for saved, current in zip(before[name], model.networks[name].weights):
                np.testing.assert_array_equal(saved, current)
        self.assertFalse(np.array_equal(before["principal"][0], model.networks["principal"].weights[0]))

    def test_justesse_counts_the_right_answers(self):
        model = Modele.initialiser(np.random.default_rng(0))
        for network in model.networks.values():
            for weights in network.weights:
                weights[:] = 0
            for biases in network.biases:
                biases[:] = 0
        model.networks["principal"].biases[-1][:] = [0.0, 1.0, 0.0]
        rows, _ = exemples(3, seed=0)
        self.assertAlmostEqual(justesse(model, rows, np.full(3, DROP)), 1.0)
        self.assertAlmostEqual(justesse(model, rows, np.full(3, TAKE)), 0.0)

    def test_pretrained_model_starts_a_real_match(self):
        policy = PolitiqueReseau(self.model, record=True)
        replay = play_match(Simulation(), policy=policy, record_frames=False)
        self.assertLessEqual(replay["duree"], 100.0)
        self.assertGreaterEqual(replay["score"], 0)
        actions = [decision.action for _, _, decision in policy.history]
        self.assertIn(TAKE, actions)
        self.assertEqual(actions[-1], GO_HOME)
