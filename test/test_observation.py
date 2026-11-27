"""Tests de l'observation sans candidat et des masques d'actions."""

from math import hypot, radians, sqrt
from unittest import TestCase

import numpy as np
from pymunk import Vec2d

from src.physique.moteur import Simulation
from src.reseaux.observation import (
    CUP_COUNT, DROP, GO_HOME, INPUT_SIZE, PILE_COUNT, STATE_SIZE, TAKE, TABLE_DIAGONAL, ZONE_COUNT,
    masks, observation,
)
from src.robots.spec import RobotGeometry
from src.terrains.officiel_2027 import START_BLOCKS, WALL_ZONES


SIDE = 380
FRONT = SIDE * sqrt(3) / 6
THREE_CUPS = RobotGeometry(
    ((-2 * FRONT, 0), (FRONT, -SIDE / 2), (FRONT, SIDE / 2)),
    (((FRONT, 0), Vec2d(1, 0)),
     ((-FRONT / 2, SIDE / 4), Vec2d(1, 0).rotated(radians(120))),
     ((-FRONT / 2, -SIDE / 4), Vec2d(1, 0).rotated(radians(-120)))),
)
# Pile de 320 × 110 mm centrée sur le premier rempart.
PILE_ON_WALL = ((90, 345, 410, 455),)


def _distance(simulation, index):
    x, y = simulation.blocks[index].position
    return hypot(x - simulation.position[0], y - simulation.position[1]) / TABLE_DIAGONAL


class ObservationTest(TestCase):
    def test_size_and_type(self):
        row = observation(Simulation(), {})
        self.assertEqual(row.shape, (INPUT_SIZE,))
        self.assertEqual(row.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(row)))

    def test_state_block_describes_the_start_position(self):
        row = observation(Simulation(), {})
        self.assertAlmostEqual(float(row[0]), 250 / 3000)
        self.assertAlmostEqual(float(row[1]), 1000 / 2000)
        self.assertAlmostEqual(float(row[2]), 1.0)
        self.assertAlmostEqual(float(row[3]), 0.0)
        self.assertAlmostEqual(float(row[4]), 1.0)
        self.assertAlmostEqual(float(row[5]), 0.0)
        self.assertAlmostEqual(float(row[6]), 0.0)
        self.assertEqual(STATE_SIZE, 79)

    def test_pile_distances_are_ratios_of_the_diagonal(self):
        simulation = Simulation()
        distances = observation(simulation, {})[STATE_SIZE:STATE_SIZE + PILE_COUNT]
        for index in range(PILE_COUNT):
            self.assertAlmostEqual(float(distances[index]), _distance(simulation, index), places=6)
            self.assertGreater(float(distances[index]), 0.0)
            self.assertLess(float(distances[index]), 1.0)

    def test_missing_piles_are_padded_with_zeros(self):
        simulation = Simulation(blocks=(START_BLOCKS[0],))
        row = observation(simulation, {})
        self.assertAlmostEqual(float(row[STATE_SIZE]), _distance(simulation, 0), places=6)
        self.assertTrue(np.all(row[STATE_SIZE + 1:STATE_SIZE + PILE_COUNT] == 0))
        self.assertTrue(np.all(row[7 + 7:7 * PILE_COUNT + 7] == 0))

    def test_empty_walls_are_free_and_unoccupied(self):
        row = observation(Simulation(), {})
        for index in range(ZONE_COUNT):
            occupied, distance, free = row[STATE_SIZE + PILE_COUNT + 3 * index:
                                           STATE_SIZE + PILE_COUNT + 3 * index + 3]
            self.assertEqual(float(occupied), 0.0)
            self.assertAlmostEqual(float(free), 1.0)
            center = (sum(point[0] for point in WALL_ZONES[index]) / 4,
                      sum(point[1] for point in WALL_ZONES[index]) / 4)
            self.assertAlmostEqual(float(distance),
                                   hypot(center[0] - 250, center[1] - 1000) / TABLE_DIAGONAL, places=6)

    def test_pile_on_a_wall_marks_the_zone_occupied(self):
        row = observation(Simulation(blocks=PILE_ON_WALL), {})
        self.assertEqual(float(row[7 + 6]), 1.0)
        self.assertEqual(float(row[STATE_SIZE + PILE_COUNT]), 1.0)
        self.assertAlmostEqual(float(row[STATE_SIZE + PILE_COUNT + 2]), 1 - 35_200 / 80_000, places=5)

    def test_held_pile_leaves_its_zone_free(self):
        simulation = Simulation(blocks=PILE_ON_WALL)
        row = observation(simulation, {1: 0})
        self.assertEqual(float(row[STATE_SIZE + PILE_COUNT]), 0.0)
        self.assertAlmostEqual(float(row[STATE_SIZE + PILE_COUNT + 2]), 1.0)


class MaskTest(TestCase):
    def test_empty_robot_can_only_take_or_go_home(self):
        result = masks(Simulation(), {})
        self.assertEqual(result.main, (True, False, True))
        self.assertEqual(result.main[TAKE], True)
        self.assertEqual(result.main[DROP], False)
        self.assertEqual(result.main[GO_HOME], True)
        self.assertEqual(len(result.take), PILE_COUNT + CUP_COUNT)
        self.assertEqual(result.drop[:ZONE_COUNT], (True,) * ZONE_COUNT)
        self.assertEqual(result.drop[ZONE_COUNT:CUP_COUNT + ZONE_COUNT], (False,) * CUP_COUNT)
        self.assertEqual(len(result.drop), ZONE_COUNT + CUP_COUNT + 3)

    def test_held_pile_enables_drop(self):
        result = masks(Simulation(), {1: 4})
        self.assertEqual(result.main, (True, True, True))
        self.assertEqual(result.drop[ZONE_COUNT:CUP_COUNT + ZONE_COUNT], (True, False, False, False))
        self.assertNotIn(4, [index for index, allowed in enumerate(result.take[PILE_COUNT:]) if allowed])

    def test_full_robot_cannot_take(self):
        result = masks(Simulation(), {1: 0, 2: 1, 3: 2, 4: 3})
        self.assertEqual(result.main[TAKE], False)
        self.assertEqual(result.main[DROP], True)
        self.assertTrue(all(result.drop[ZONE_COUNT:CUP_COUNT + ZONE_COUNT]))

    def test_pile_on_a_wall_is_not_pickable(self):
        result = masks(Simulation(blocks=PILE_ON_WALL), {})
        self.assertFalse(result.take[0])
        self.assertEqual(result.main, (False, False, True))

    def test_cups_beyond_the_robot_are_masked(self):
        result = masks(Simulation(robot=THREE_CUPS), {})
        self.assertEqual(result.take[PILE_COUNT:], (True, True, True, False))

    def test_nothing_left_to_do_keeps_only_go_home(self):
        simulation = Simulation(blocks=())
        result = masks(simulation, {})
        self.assertEqual(result.main, (False, False, True))
