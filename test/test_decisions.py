"""Tests de la politique à trois têtes et de la boucle de décision."""

from unittest import TestCase

import numpy as np
from pymunk import Vec2d

from src.actions.approche import _drop_pose, _drop_target, _wall_drop_zones
from src.actions.execution import _action_state
from src.deroulement.runner import play_match
from src.physique.moteur import Simulation
from src.reseaux.mlp import Network
from src.reseaux.observation import (
    CUP_COUNT, DROP, DROP_OUTPUTS, GO_HOME, INPUT_SIZE, PILE_COUNT, TAKE, TAKE_OUTPUTS, ZONE_COUNT,
)
from src.reseaux.politique import OFFSET_LIMIT_MM, OFFSET_LIMIT_RAD, Decision, Modele, PolitiqueReseau
from src.terrains.officiel_2027 import START_BLOCKS


def _network(layers, bias=None):
    network = Network(np.random.default_rng(0), layers=layers)
    for weights in network.weights:
        weights[:] = 0
    for values in network.biases:
        values[:] = 0
    if bias is not None:
        network.biases[-1][:] = bias
    return network


def _policy(principal=(0, 0, 0), take=None, drop=None, **options):
    return PolitiqueReseau(Modele({
        "principal": _network((INPUT_SIZE, 8, 3), principal),
        "prise": _network((INPUT_SIZE, 8, TAKE_OUTPUTS), take),
        "depot": _network((INPUT_SIZE, 8, DROP_OUTPUTS), drop),
    }), **options)


class AlternativesTest(TestCase):
    def test_empty_robot_only_offers_take_and_go_home(self):
        decisions = _policy().alternatives(Simulation(), {})
        self.assertTrue(all(decision.action in (TAKE, GO_HOME) for decision in decisions))
        self.assertEqual(len([decision for decision in decisions if decision.action == TAKE]),
                         PILE_COUNT * CUP_COUNT)
        self.assertEqual(len(decisions), PILE_COUNT * CUP_COUNT + 1)

    def test_go_home_wins_when_the_main_head_prefers_it(self):
        decisions = _policy(principal=(0, 0, 5)).alternatives(Simulation(), {})
        self.assertEqual(decisions[0], Decision(GO_HOME))

    def test_masked_drop_is_never_proposed(self):
        decisions = _policy(principal=(0, 5, 0)).alternatives(Simulation(), {})
        self.assertEqual(decisions[0].action, TAKE)
        self.assertTrue(all(decision.action != DROP for decision in decisions))

    def test_drop_alternatives_follow_the_held_cup(self):
        decisions = _policy(principal=(0, 5, 0)).alternatives(Simulation(), {2: 0})
        drops = [decision for decision in decisions if decision.action == DROP]
        self.assertEqual(len(drops), ZONE_COUNT)
        self.assertTrue(all(decision.cup == 2 for decision in drops))
        self.assertEqual({decision.zone for decision in drops}, set(range(ZONE_COUNT)))

    def test_offsets_are_normalised_and_clipped(self):
        drop = (*([0.0] * (ZONE_COUNT + CUP_COUNT)), 0.5, 1.0, -2.0)
        decisions = _policy(principal=(0, 5, 0), drop=drop).alternatives(Simulation(), {1: 0})
        drops = [decision for decision in decisions if decision.action == DROP]
        self.assertAlmostEqual(drops[0].offset_x, OFFSET_LIMIT_MM / 2)
        self.assertAlmostEqual(drops[0].offset_y, OFFSET_LIMIT_MM)
        self.assertAlmostEqual(drops[0].offset_angle, -OFFSET_LIMIT_RAD)

    def test_order_is_deterministic_without_rng(self):
        self.assertEqual(_policy().alternatives(Simulation(), {}),
                         _policy().alternatives(Simulation(), {}))

    def test_random_match_shuffles_the_same_decisions(self):
        ordered = _policy().alternatives(Simulation(), {})
        shuffled = _policy(random_match=True, rng=np.random.default_rng(3)).alternatives(Simulation(), {})
        self.assertEqual(set(shuffled), set(ordered))
        self.assertNotEqual(shuffled, ordered)

    def test_history_is_recorded_on_demand(self):
        quiet = _policy()
        quiet.observe(quiet.alternatives(Simulation(), {})[0])
        self.assertEqual(quiet.history, [])
        recording = _policy(record=True)
        decision = recording.alternatives(Simulation(), {})[0]
        recording.observe(decision)
        row, score, saved = recording.history[0]
        self.assertEqual(row.shape, (INPUT_SIZE,))
        self.assertEqual(score, 0)
        self.assertEqual(saved, decision)


class DropPoseTest(TestCase):
    def test_pose_matches_the_planned_drop(self):
        simulation = Simulation()
        block = simulation.blocks[0]
        start, _, _ = _action_state(simulation)
        destination = Vec2d(400, 400)
        _, expected = _drop_target(block, destination, 0.3, start)
        pose = _drop_pose(block, destination, 0.3)
        self.assertAlmostEqual(pose.angle, block.angle + expected)

    def test_guard_rejects_a_pose_far_from_the_requested_zone(self):
        block = Simulation().blocks[0]
        pose = _drop_pose(block, Vec2d(250, 400), 0.0)
        self.assertIn(0, _wall_drop_zones(pose)[0])
        pose = _drop_pose(block, Vec2d(1500, 1000), 0.0)
        self.assertFalse(_wall_drop_zones(pose)[1])


class MatchDecisionTest(TestCase):
    def test_short_match_takes_drops_and_returns(self):
        policy = _policy(record=True)
        replay = play_match(Simulation(blocks=(START_BLOCKS[0],)), policy=policy, record_frames=True)
        labels = [frame["action"] for frame in replay["frames"]]
        self.assertEqual(labels[0], "Départ")
        self.assertTrue(any(label.startswith("Prise pile 1") for label in labels))
        self.assertTrue(any(label.startswith("Dépôt pile 1 · rempart 1") for label in labels))
        self.assertIn("Retour demandé", labels)
        self.assertEqual([decision.action for _, _, decision in policy.history], [TAKE, DROP, GO_HOME])
        self.assertGreaterEqual(replay["score"], 8)
        self.assertLess(replay["duree"], 100)

    def test_go_home_policy_returns_without_moving(self):
        replay = play_match(Simulation(), policy=_policy(principal=(0, 0, 5)), record_frames=False)
        self.assertEqual(replay["score"], 10)
        self.assertEqual(replay["duree"], 0.0)

    def test_full_match_only_plays_allowed_actions(self):
        policy = _policy(record=True)
        replay = play_match(Simulation(), policy=policy, record_frames=False)
        self.assertLessEqual(replay["duree"], 100)
        self.assertGreaterEqual(replay["score"], 0)
        held = {}
        for _, _, decision in policy.history:
            if decision.action == TAKE:
                self.assertNotIn(decision.cup, held)
                held[decision.cup] = decision.pile
            elif decision.action == DROP:
                self.assertIn(decision.cup, held)
                held.pop(decision.cup)
            else:
                self.assertEqual(decision.action, GO_HOME)
        self.assertGreaterEqual(len(policy.history), 3)
