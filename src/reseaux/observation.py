"""Observation d'une décision et masques des actions possibles."""

from dataclasses import dataclass
from math import cos, hypot, sin

import numpy as np

from ..regles.phases import MATCH_SECONDS
from ..regles.score_2027 import free_zone_ratio, scoring_zones
from ..terrains.officiel_2027 import START_BLOCKS, TABLE_HEIGHT, TABLE_WIDTH, WALL_ZONES


TABLE_DIAGONAL = hypot(TABLE_WIDTH, TABLE_HEIGHT)
PILE_COUNT = 10
ZONE_COUNT = len(WALL_ZONES)
CUP_COUNT = 4
TAKE, DROP, GO_HOME = range(3)
MAIN_OUTPUTS = 3
OFFSET_COUNT = 3
TAKE_OUTPUTS = PILE_COUNT + CUP_COUNT
DROP_OUTPUTS = ZONE_COUNT + CUP_COUNT + OFFSET_COUNT
STATE_SIZE = 4 + 3 + 7 * PILE_COUNT + 2
INPUT_SIZE = STATE_SIZE + PILE_COUNT + 3 * ZONE_COUNT


@dataclass(frozen=True)
class Masks:
    """Sorties autorisées par tête : principale, prise et dépôt."""
    main: tuple[bool, ...]
    take: tuple[bool, ...]
    drop: tuple[bool, ...]


def _pose(position, angle):
    x, y = position
    return x / TABLE_WIDTH, y / TABLE_HEIGHT, cos(angle), sin(angle)


def _center(polygon):
    return (sum(point[0] for point in polygon) / len(polygon),
            sum(point[1] for point in polygon) / len(polygon))


def _distance_ratio(position, target):
    return hypot(target[0] - position[0], target[1] - position[1]) / TABLE_DIAGONAL


def _scored(blocks, carried):
    return tuple((index, block, scoring_zones(block))
                 for index, block in enumerate(blocks) if index not in carried)


def observation(simulation, held):
    """Encode l'état du match et les zones en un vecteur de INPUT_SIZE valeurs."""
    blocks = simulation.blocks
    carried = set(held.values())
    scored = _scored(blocks, carried)
    state = [*_pose(simulation.position, simulation.heading),
             (MATCH_SECONDS - simulation.time) / MATCH_SECONDS, simulation.score / 80,
             len(held) / len(simulation.geometry.mounts)]
    built = 0
    for index, block in enumerate(blocks[:PILE_COUNT]):
        is_held = index in carried
        in_zone = not is_held and scoring_zones(block)[1]
        x, y = block.position
        in_stock = not is_held and any(left <= x <= right and top <= y <= bottom
                                       for left, top, right, bottom in START_BLOCKS)
        built += in_zone
        state.extend((*_pose(block.position, block.angle), in_stock, is_held, in_zone))
    state.extend([0] * (7 * max(0, PILE_COUNT - len(blocks))))
    walls = {zone for _, _, (zones, _) in scored for zone in zones}
    state.extend(((len(blocks) - len(held) - built) / PILE_COUNT, len(walls) / ZONE_COUNT))
    # Une pile absente du terrain garde une distance nulle, comme le reste de son bloc.
    state.extend(_distance_ratio(simulation.position, blocks[index].position) if index < len(blocks) else 0.0
                 for index in range(PILE_COUNT))
    for index, zone in enumerate(WALL_ZONES):
        state.extend((any(index in zones for _, _, (zones, _) in scored),
                      _distance_ratio(simulation.position, _center(zone)),
                      free_zone_ratio(zone, (block for _, block, _ in scored))))
    if len(state) != INPUT_SIZE:
        raise ValueError("Observation de taille inattendue.")
    return np.asarray(state, dtype=np.float32)


def masks(simulation, held):
    """Masque les sorties qu'un état rend impossibles, sans planifier de trajet."""
    blocks = simulation.blocks
    carried = set(held.values())
    cups = len(simulation.geometry.mounts)
    free_cups = tuple(cup <= cups and cup not in held for cup in range(1, CUP_COUNT + 1))
    held_cups = tuple(cup in held for cup in range(1, CUP_COUNT + 1))
    pickable = tuple(index < len(blocks) and index not in carried and not scoring_zones(blocks[index])[1]
                     for index in range(PILE_COUNT))
    main = (any(pickable) and any(free_cups), bool(held), True)
    # Une zone déjà construite reste déposable tant que la pile touche le rempart.
    return Masks(main, pickable + free_cups, (True,) * ZONE_COUNT + held_cups + (True,) * 3)
