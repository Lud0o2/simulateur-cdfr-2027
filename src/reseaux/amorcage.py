"""Situations synthétiques étiquetées pour amorcer la tête principale.

Chaque situation n'a qu'une bonne réponse parmi `take`, `drop` et `goHome` :
la construction évite les cas ambigus, donc aucun masque n'est nécessaire.
"""

from functools import lru_cache
from math import cos, pi, sin

import numpy as np

from ..physique.moteur import Simulation
from ..regles.phases import BUILD_DEADLINE
from ..regles.score_2027 import scoring_zones
from ..strategies.poses import CENTERED_DROPS
from ..terrains.officiel_2027 import START_BLOCKS, TABLE_HEIGHT, TABLE_WIDTH
from .mlp import LEARNING_RATE
from .observation import CUP_COUNT, DROP, GO_HOME, INPUT_SIZE, MAIN_OUTPUTS, PILE_COUNT, TAKE, observation
from .politique import Modele


PILE_WIDTH = START_BLOCKS[0][2] - START_BLOCKS[0][0]
PILE_HEIGHT = START_BLOCKS[0][3] - START_BLOCKS[0][1]
EXAMPLE_COUNT = 4000
PASSES = 32
MAX_PASSES = 512


def _rectangle(x, y):
    return (x - PILE_WIDTH / 2, y - PILE_HEIGHT / 2, x + PILE_WIDTH / 2, y + PILE_HEIGHT / 2)


@lru_cache(maxsize=1)
def _mounts():
    from ..robots.loader import load_robot

    return load_robot().mounts


def _pose(rng):
    """Pose du robot à l'intérieur de la table, cap quelconque."""
    inset = 200
    return (float(rng.uniform(inset, TABLE_WIDTH - inset)),
            float(rng.uniform(inset, TABLE_HEIGHT - inset)),
            float(rng.uniform(-pi, pi)))


def _scattered(rng, count):
    """Piles posées au hasard sur la table, sans contrainte de zone."""
    return tuple(_rectangle(float(rng.uniform(PILE_WIDTH / 2, TABLE_WIDTH - PILE_WIDTH / 2)),
                            float(rng.uniform(PILE_HEIGHT / 2, TABLE_HEIGHT - PILE_HEIGHT / 2)))
                 for _ in range(count))


def _in_stock(rng, count):
    """Piles laissées dans les stocks initiaux, comme au départ d'un match."""
    return tuple(START_BLOCKS[int(rng.integers(len(START_BLOCKS)))] for _ in range(count))


def _in_zones(rng, count):
    """Piles réparties dans les remparts, donc dans une zone de construction."""
    piles = []
    while len(piles) < count:
        site, axis = CENTERED_DROPS[int(rng.integers(len(CENTERED_DROPS)))]
        shift = float(rng.uniform(-110, 110))
        piles.append(_rectangle(site[0] + cos(axis) * shift, site[1] + sin(axis) * shift))
    return tuple(piles)


def _held_near_mounts(pose):
    """Piles posées juste devant chaque ventouse, pour simuler un chargement complet."""
    x, y, heading = pose
    cosine, sine = cos(heading), sin(heading)
    piles = []
    for mount, facing in _mounts():
        normal = facing.rotated(heading)
        center = (x + mount[0] * cosine - mount[1] * sine + normal.x * (PILE_HEIGHT / 2 + 20),
                  y + mount[0] * sine + mount[1] * cosine + normal.y * (PILE_HEIGHT / 2 + 20))
        piles.append(_rectangle(*center))
    return tuple(piles)


def _simulation(blocks, pose, rng):
    simulation = Simulation(blocks=blocks)
    simulation.place_robot(*pose)
    simulation.time = float(rng.uniform(0, BUILD_DEADLINE))
    return simulation


def etiquette(cups, prenables):
    """Réponse unique pour un nombre de ventouses chargées et de piles prenables."""
    if cups < CUP_COUNT and prenables:
        return TAKE
    return DROP if cups else GO_HOME


def _build(rng, cups, free):
    """Construit une situation de `PILE_COUNT` piles et renvoie son observation étiquetée."""
    pose = _pose(rng)
    entries = [("tenue", cup, rectangle) for cup, rectangle in enumerate(_held_near_mounts(pose)[:cups], 1)]
    rest = PILE_COUNT - cups
    # Une pile restée en stock serait prenable : elle n'est possible qu'une fois les ventouses pleines.
    stock = int(rng.integers(0, rest - free + 1)) if rest - free and cups == CUP_COUNT else 0
    zones = rest - free - stock
    entries += [("libre", None, rectangle)
                for rectangle in (*_in_stock(rng, stock), *_scattered(rng, free), *_in_zones(rng, zones))]
    # L'ordre des piles est mélangé pour que la position dans le bloc ne renseigne jamais la réponse.
    entries = [entries[index] for index in rng.permutation(len(entries))]
    simulation = _simulation(tuple(rectangle for _, _, rectangle in entries), pose, rng)
    # Une pile tirée au hasard peut tomber dans une zone : l'étiquette suit l'état obtenu.
    prenables = sum(1 for index, (kind, _, _) in enumerate(entries)
                    if kind == "libre" and not scoring_zones(simulation.blocks[index])[1])
    cups_used = {cup: index for index, (kind, cup, _) in enumerate(entries) if kind == "tenue"}
    return observation(simulation, cups_used), etiquette(cups, prenables)


def _expect(rng, cups, free, expected):
    """Tire une situation dont l'étiquette réelle est celle attendue."""
    for _ in range(16):
        row, label = _build(rng, cups, free)
        if label == expected:
            return row, expected
    raise ValueError("Aucune situation correspondante trouvée.")


def situation_prise(rng):
    """Ventouse libre et pile hors zone : la réponse est `take`."""
    return _expect(rng, int(rng.integers(0, CUP_COUNT)), int(rng.integers(1, PILE_COUNT - CUP_COUNT)), TAKE)


def situation_depot(rng):
    """Chargement complet, ou chargement partiel sans pile prenable : la réponse est `drop`."""
    if rng.random() < 0.6:
        return _expect(rng, CUP_COUNT, int(rng.integers(0, PILE_COUNT - CUP_COUNT)), DROP)
    return _expect(rng, int(rng.integers(1, CUP_COUNT + 1)), 0, DROP)


def situation_retour(rng):
    """Robot vide et aucune pile hors zone de construction : la réponse est `goHome`."""
    return _expect(rng, 0, 0, GO_HOME)


SITUATIONS = (situation_prise, situation_depot, situation_retour)


def exemples(count, *, seed=0, situations=SITUATIONS):
    """Tire `count` situations étiquetées, à parts égales entre les cas puis mélangées."""
    rng = np.random.default_rng(seed)
    rows = np.empty((count, INPUT_SIZE), dtype=np.float32)
    actions = np.empty(count, dtype=np.int64)
    for index in range(count):
        row, action = situations[index % len(situations)](rng)
        rows[index] = row
        actions[index] = action
    order = rng.permutation(count)
    return rows[order], actions[order]


def justesse(model, rows, actions):
    """Part des situations où la tête principale donne la bonne réponse."""
    return float(np.mean(np.argmax(model.networks["principal"].forward(rows), axis=1) == actions))


def entrainer_principal(model, rows, actions, rng, *, passes=PASSES, learning_rate=LEARNING_RATE):
    """Apprend le bon choix parmi les trois actions, sur les trois sorties à la fois."""
    targets = np.zeros((len(rows), MAIN_OUTPUTS), dtype=np.float32)
    targets[np.arange(len(rows)), actions] = 1.0
    masks = np.ones_like(targets)
    for _ in range(passes):
        model.networks["principal"].train(rows, targets, rng, learning_rate=learning_rate, mask=masks)
    return model


def amorcer(*, model=None, examples=EXAMPLE_COUNT, validation=None, seed=0, passes=PASSES,
            max_passes=MAX_PASSES, learning_rate=LEARNING_RATE, verbose=False):
    """Entraîne la tête principale jusqu'à 100 % de justesse sur des situations non vues.

    La justesse est mesurée sur un tirage distinct, pour ne pas s'arrêter sur une
    simple mémorisation des exemples.
    """
    rows, actions = exemples(examples, seed=seed)
    held_rows, held_actions = exemples(max(60, examples // 4) if validation is None else validation,
                                       seed=seed + 1000)
    rng = np.random.default_rng(seed + 1)
    model = Modele.initialiser(np.random.default_rng(seed)) if model is None else model
    history = []
    for _ in range(max(1, max_passes // max(1, passes))):
        entrainer_principal(model, rows, actions, rng, passes=passes, learning_rate=learning_rate)
        history.append(justesse(model, held_rows, held_actions))
        if verbose:
            print(f"Amorçage · {len(history) * passes} passes · justesse {history[-1]:.1%}", flush=True)
        if history[-1] == 1.0:
            break
    return model, history
