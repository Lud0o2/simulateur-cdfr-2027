"""Entraînement et évaluation du réseau sur des matchs simulés."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .infra.notificateur import completion_beep
from .infra.ressources import MODELE
from .match import play_match, save_replay
from .physique.moteur import Simulation
from .reseaux.amorcage import EXAMPLE_COUNT, MAX_PASSES, PASSES, amorcer
from .reseaux.entrainement import (
    ContexteEntrainement, _train_model_endless as _train_model_endless_impl,
    _train_model as _train_model_impl, train_model as _train_model_run,
)
from .reseaux.mlp import (
    EPOCHS, LEARNING_RATE, LEARNING_RATE_FLOOR, LEARNING_RATE_HALVING, MAX_STEPS, Network, _learning_rate,
)
from .reseaux.observation import TABLE_DIAGONAL
from .reseaux.politique import Modele, PolitiqueReseau
from .recompenses.construction_temps import ConstructionTemps
from .evaluation.metriques import _format_elapsed, _replay_rank


EXPLORATION_INTERVAL = 8
PROGRESS_WINDOW = 50  # matchs d'entraînement sans nouveau record autonome
MODEL = MODELE
RECOMPENSE = ConstructionTemps()


def _contexte():
    return ContexteEntrainement(
        play_match=play_match,
        simulation=Simulation,
        policy=PolitiqueReseau,
        network=Modele.initialiser,
        process_pool=ProcessPoolExecutor,
        save_replay=save_replay,
        recompense=RECOMPENSE,
        replay_rank=_replay_rank,
        learning_rate=_learning_rate,
        format_elapsed=_format_elapsed,
        progress_window=PROGRESS_WINDOW,
        exploration_interval=EXPLORATION_INTERVAL,
    )


def _charger_modele(path, *, resume):
    if not path.exists():
        return None
    try:
        return Modele.load(path)
    except ValueError:
        if resume:
            raise
        print(f"Modèle {path} d’un ancien schéma : nouveau réseau.", flush=True)
        return None


def train_matches(count, seed, incumbent=None, *, resume=False, learning_rate=None):
    return _train_model_run(_contexte(), count, seed, incumbent, resume=resume,
                            learning_rate=learning_rate)


def _train_endless(seed, model, incumbent, *, resume, learning_rate=None):
    return _train_model_endless_impl(_contexte(), seed, model, incumbent, resume=resume,
                                     learning_rate=learning_rate)


def _train_matches(count, seed, incumbent, resume, workers, run_matches, *, on_record=None,
                   on_generation=None, learning_rate=None):
    return _train_model_impl(_contexte(), count, seed, incumbent, resume, workers, run_matches,
                             on_record=on_record, on_generation=on_generation,
                             learning_rate=learning_rate)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Entraîne le réseau et teste de nouvelles poses de dépôt.")
    duration = train.add_mutually_exclusive_group()
    duration.add_argument("--matches", type=int, default=12)
    duration.add_argument("--endless", action="store_true",
                          help=f"Repart de zéro après {PROGRESS_WINDOW} matchs sans amélioration.")
    train.add_argument("--seed", type=int, default=7, help="Graine des tirages (par défaut : %(default)s).")
    train.add_argument("--resume", action="store_true", help="Repart des poids du fichier choisi.")
    train.add_argument("--learning-rate", type=float, default=None, metavar="TAUX",
                       help="Pas d’apprentissage fixe ; par défaut, il diminue avec les matchs déjà joués.")
    commands.add_parser("compare", help="Compare le réseau sauvegardé à l’étape 4 sur la table officielle.")
    amorce = commands.add_parser("amorce", help="Amorce la tête principale sur des situations synthétiques.")
    amorce.add_argument("--examples", type=int, default=EXAMPLE_COUNT,
                        help="Nombre de situations tirées (par défaut : %(default)s).")
    amorce.add_argument("--seed", type=int, default=7, help="Graine des tirages (par défaut : %(default)s).")
    amorce.add_argument("--passes", type=int, default=PASSES,
                        help="Passes d’apprentissage entre deux mesures (par défaut : %(default)s).")
    amorce.add_argument("--max-passes", type=int, default=MAX_PASSES,
                        help="Budget total de passes (par défaut : %(default)s).")
    amorce.add_argument("--learning-rate", type=float, default=None, metavar="TAUX",
                        help="Pas d’apprentissage fixe.")
    amorce.add_argument("--resume", action="store_true", help="Repart des poids du fichier choisi.")
    parser.add_argument("--model", type=Path, default=MODEL)
    args = parser.parse_args()
    try:
        if args.command == "train":
            if args.matches < 1:
                parser.error("--matches doit être strictement positif.")
            if args.learning_rate is not None and not args.learning_rate > 0:
                parser.error("--learning-rate doit être strictement positif.")
            incumbent = _charger_modele(args.model, resume=args.resume)
            if args.endless:
                _train_endless(args.seed, args.model, incumbent, resume=args.resume,
                               learning_rate=args.learning_rate)
                return
            model, replay = train_matches(args.matches, args.seed, incumbent, resume=args.resume,
                                          learning_rate=args.learning_rate)
            model.save(args.model)
            number, _ = save_replay(replay)
            print(f"Session · {replay['score']} points en {replay['duree']:.2f} s · replay {number}", flush=True)
            completion_beep()
            return

        if args.command == "amorce":
            if min(args.examples, args.passes, args.max_passes) < 1:
                parser.error("--examples, --passes et --max-passes doivent être strictement positifs.")
            if args.learning_rate is not None and not args.learning_rate > 0:
                parser.error("--learning-rate doit être strictement positif.")
            incumbent = _charger_modele(args.model, resume=args.resume) if args.resume else None
            model, history = amorcer(
                model=incumbent, examples=args.examples, seed=args.seed, passes=args.passes,
                max_passes=args.max_passes,
                learning_rate=LEARNING_RATE if args.learning_rate is None else args.learning_rate,
                verbose=True,
            )
            model.save(args.model)
            print(f"Amorçage · {history[-1]:.1%} de réponses justes sur des situations non vues"
                  f" · {len(history) * args.passes} passes · {args.model}", flush=True)
            completion_beep()
            return

        model = Modele.load(args.model)
        reference = play_match(Simulation(), record_frames=False)
        replay = play_match(Simulation(), policy=PolitiqueReseau(model))
        score = replay["score"]
        replay.update(strategie="reseau", score_reference=reference["score"])
        number, _ = save_replay(replay)
        print(f"Réseau {score} points en {replay['duree']:.2f} s · "
              f"référence {reference['score']} points en {reference['duree']:.2f} s · replay {number}", flush=True)
        completion_beep()
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
