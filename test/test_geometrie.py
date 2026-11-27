"""Tests de l'aire des polygones et de la surface libre des remparts."""

from math import cos, pi, radians, sin
from unittest import TestCase

from src.domaine.geometrie import (
    convex_intersection, convex_intersection_area, polygon_area, rectangle_corners,
)
from src.domaine.modele import Block
from src.regles.score_2027 import free_zone_ratio, zone_contact
from src.terrains.officiel_2027 import WALL_ZONES


def _block(center, size, angle=0.0):
    cosine, sine = cos(angle), sin(angle)
    half_width, half_height = size[0] / 2, size[1] / 2
    corners = tuple((center[0] + x * cosine - y * sine, center[1] + x * sine + y * cosine)
                    for x, y in ((-half_width, -half_height), (half_width, -half_height),
                                 (half_width, half_height), (-half_width, half_height)))
    return Block(tuple(center), angle, corners)


class AireTest(TestCase):
    def test_rectangle_area(self):
        self.assertAlmostEqual(polygon_area(rectangle_corners((0, 0, 400, 200))), 80_000.0)

    def test_rotation_preserves_area(self):
        self.assertAlmostEqual(polygon_area(_block((1500, 1000), (320, 110), pi / 5).corners), 35_200.0)

    def test_aligned_vertices_have_no_area(self):
        self.assertEqual(polygon_area(((0, 0), (10, 0), (20, 0))), 0.0)

    def test_area_does_not_depend_on_the_vertex_order(self):
        corners = rectangle_corners((0, 0, 400, 200))
        self.assertAlmostEqual(polygon_area(tuple(reversed(corners))), 80_000.0)


class IntersectionTest(TestCase):
    def test_disjoint_polygons(self):
        zone = rectangle_corners((0, 0, 200, 100))
        self.assertEqual(convex_intersection(rectangle_corners((300, 300, 400, 400)), zone), ())
        self.assertEqual(convex_intersection_area(rectangle_corners((300, 300, 400, 400)), zone), 0.0)

    def test_contained_polygon_keeps_its_area(self):
        zone = rectangle_corners((0, 0, 400, 200))
        self.assertAlmostEqual(convex_intersection_area(rectangle_corners((50, 50, 150, 150)), zone),
                               10_000.0)

    def test_identical_polygons(self):
        zone = rectangle_corners((0, 0, 400, 200))
        self.assertAlmostEqual(convex_intersection_area(zone, zone), 80_000.0)

    def test_partial_overhang(self):
        zone = rectangle_corners((-200, -100, 200, 100))
        self.assertAlmostEqual(convex_intersection_area(rectangle_corners((140, -55, 460, 55)), zone),
                               6_600.0)

    def test_rotated_clip(self):
        diamond = ((-100, 0), (0, -100), (100, 0), (0, 100))
        self.assertAlmostEqual(convex_intersection_area(rectangle_corners((-20, -20, 20, 20)), diamond),
                               1_600.0)
        self.assertAlmostEqual(convex_intersection_area(rectangle_corners((-20, -20, 20, 20)),
                                                        tuple(reversed(diamond))), 1_600.0)

    def test_rotated_subject(self):
        zone = rectangle_corners((-200, -100, 200, 100))
        block = _block((0, 0), (100, 60), pi / 4)
        self.assertAlmostEqual(convex_intersection_area(block.corners, zone), polygon_area(block.corners))


class SurfaceLibreTest(TestCase):
    def test_empty_zone_is_entirely_free(self):
        self.assertAlmostEqual(free_zone_ratio(WALL_ZONES[0], ()), 1.0)

    def test_centered_pile_leaves_the_expected_share(self):
        pile = _block((250, 400), (320, 110))
        self.assertAlmostEqual(free_zone_ratio(WALL_ZONES[0], (pile,)), 1 - 35_200 / 80_000)

    def test_distant_pile_is_ignored(self):
        self.assertAlmostEqual(free_zone_ratio(WALL_ZONES[0], (_block((1500, 1000), (320, 110)),)), 1.0)

    def test_overhanging_pile_only_covers_its_overlap(self):
        pile = _block((550, 400), (320, 110))
        self.assertAlmostEqual(free_zone_ratio(WALL_ZONES[0], (pile,)), 1 - 6_600 / 80_000)

    def test_two_piles_do_not_cover_more_than_the_zone(self):
        piles = (_block((150, 350), (200, 100)), _block((150, 450), (200, 100)))
        self.assertGreaterEqual(free_zone_ratio(WALL_ZONES[0], piles), 0.0)
        self.assertLess(free_zone_ratio(WALL_ZONES[0], piles), 1.0)


class ContactZoneTest(TestCase):
    def test_pile_on_a_wall_touches_its_zone(self):
        self.assertTrue(zone_contact(_block((250, 400), (320, 110)), 0))

    def test_overhanging_pile_still_touches_the_wall(self):
        self.assertTrue(zone_contact(_block((550, 400), (320, 110)), 0))

    def test_pile_far_from_every_wall_touches_none(self):
        block = _block((1500, 1000), (320, 110))
        self.assertFalse(any(zone_contact(block, index) for index in range(len(WALL_ZONES))))

    def test_rotated_wall_is_detected(self):
        zone = WALL_ZONES[2]
        center = tuple(sum(point[axis] for point in zone) / len(zone) for axis in (0, 1))
        self.assertTrue(zone_contact(_block(center, (320, 110), radians(90)), 2))

    def test_contact_reports_the_touched_index_only(self):
        self.assertFalse(zone_contact(_block((250, 400), (320, 110)), 1))
