"""Boucle de décision d'une politique neuronale : prise, dépôt ou retour."""

from pymunk import Vec2d

from ..actions.approche import _drop_pose, _pickup_approach, _wall_drop_zones
from ..actions.depose import place_pile
from ..actions.execution import _action_state
from ..actions.prise import _take_pickup
from ..regles.phases import BUILD_DEADLINE
from ..reseaux.observation import GO_HOME, TAKE
from .poses import CENTERED_DROPS


def _take(simulation, record, decision, planner=None):
    state = _action_state(simulation)
    approach = _pickup_approach(simulation, simulation.blocks[decision.pile], decision.cup, state,
                                planner=planner)
    if approach is None:
        return False
    label = f"Prise pile {decision.pile + 1} · ventouse {decision.cup}"

    def advance(seconds):
        simulation.advance(seconds)
        record(label)

    return _take_pickup(simulation, decision.pile, decision.cup, approach, advance=advance,
                        deadline=BUILD_DEADLINE)


def _deposit(simulation, record, decision, held, planner=None):
    index = held[decision.cup]
    site, axis = CENTERED_DROPS[decision.zone]
    destination = site + Vec2d(decision.offset_x, decision.offset_y).rotated(axis)
    angle = axis + decision.offset_angle
    if decision.zone not in _wall_drop_zones(_drop_pose(simulation.blocks[index], destination, angle))[0]:
        return False
    label = f"Transport pile {index + 1} · ventouse {decision.cup}"

    def advance(seconds):
        simulation.advance(seconds)
        record(label)

    def release():
        record(f"Dépôt pile {index + 1} · rempart {decision.zone + 1}")

    return place_pile(simulation, decision.cup, destination.x, destination.y, angle, advance=advance,
                      deadline=BUILD_DEADLINE, on_release=release, planner=planner)


def _play_decisions(simulation, record, policy, planner=None):
    """Enchaîne les décisions d'une politique jusqu'au retour ou à la fin de la construction."""
    held = {}
    missed = set()
    while simulation.time < BUILD_DEADLINE:
        played = False
        for decision in policy.alternatives(simulation, held):
            if decision.action == GO_HOME:
                policy.observe(decision)
                record("Retour demandé")
                return
            if decision.action == TAKE:
                if ((decision.pile, decision.cup) in missed
                        or not _take(simulation, record, decision, planner)):
                    missed.add((decision.pile, decision.cup))
                    continue
                held[decision.cup] = decision.pile
                missed.clear()
                policy.observe(decision)
                record(f"Pile {decision.pile + 1} tenue · {len(held)} pile(s) en charge")
            elif not _deposit(simulation, record, decision, held, planner):
                continue
            else:
                held.pop(decision.cup)
                policy.observe(decision)
                record(f"{len(held)} pile(s) en charge")
            played = True
            break
        if not played:
            return
