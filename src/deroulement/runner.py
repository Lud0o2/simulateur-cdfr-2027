"""Déroulement d'un match : construction, retour et replay."""

from ..actions.retour import _return_home
from ..physique.moteur import Simulation
from ..regles.phases import FRAME_STEP, MATCH_SECONDS
from ..replay.recorder import _frame
from ..strategies.decisions import _play_decisions
from ..strategies.lots import _play_batches
from ..strategies.poses import ALTERNATE_DROPS, CENTERED_DROPS
from ..strategies.reference import _play_reference


def play_match(simulation: Simulation, *, batches=False, policy=None, record_frames=True,
               full_match=False, drop_poses=None, planner=None):
    batches = batches or policy is not None
    frames = []
    peak = (0, -round(simulation.time, 6))

    def record(label, bonus=None):
        nonlocal peak
        points = None
        if full_match:
            points = simulation.score + (bonus or 0)
            peak = max(peak, (points, -round(simulation.time, 6)))
        if not record_frames:
            return
        if not full_match and frames and simulation.time == 0 and bonus is None:
            return
        frame = _frame(simulation, label, score=points)
        if not full_match:
            frame["score"] += bonus or 0
        if frames and frames[-1]["t"] == frame["t"]:
            if (batches and bonus is None and frames[-1]["score"] == frame["score"]
                    and frames[-1]["action"].startswith(("Pile ", "Dépôt "))):
                return
            frames[-1] = frame
        else:
            frames.append(frame)

    record("Départ")
    if batches:
        if getattr(policy, "alternatives", None) is not None:
            _play_decisions(simulation, record, policy, planner=planner)
        else:
            if drop_poses is None:
                drop_poses = tuple(dict.fromkeys((*CENTERED_DROPS, *ALTERNATE_DROPS)))
            _play_batches(simulation, record, policy, drop_poses, planner=planner)
    else:
        _play_reference(simulation, record)

    _return_home(simulation, record, planner=planner)
    bonus = simulation.return_score
    if full_match and simulation.time < MATCH_SECONDS:
        # Le retour est acquis quand le robot termine à l'arrêt et y reste jusqu'au buzzer.
        idle = f"À l’arrêt · Retour +{bonus}" if bonus else "À l’arrêt"
        record(idle, bonus)
        while not simulation.settled and simulation.time < MATCH_SECONDS:
            simulation.advance(min(FRAME_STEP, MATCH_SECONDS - simulation.time))
            record(idle, bonus)
        simulation.advance(MATCH_SECONDS - simulation.time)
    record(f"Fin du match · Retour +{bonus}" if bonus else "Fin du match", bonus)
    replay = {"obstacles": simulation.obstacles, "frames": frames,
              "score": simulation.score + bonus, "score_retour": bonus, "duree": round(simulation.time, 6)}
    if full_match:
        replay.update(score_max=peak[0], temps_score_max=-peak[1])
    return replay


