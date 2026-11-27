"""Tests de la boucle d'entraînement du modèle à trois têtes."""

import io
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from src.evaluation.metriques import _replay_rank
from src.recompenses.construction_temps import ConstructionTemps
from src.regles.phases import MATCH_SECONDS
from src.reseaux.entrainement import (
    ContexteEntrainement, _train_model, _train_model_endless, train_model,
)
from src.reseaux.mlp import LEARNING_RATE, LEARNING_RATE_HALVING, _learning_rate
from src.reseaux.observation import INPUT_SIZE, TAKE
from src.reseaux.politique import Decision, Modele, PolitiqueReseau


def _decision():
    return Decision(TAKE, pile=0, cup=1)


def _contexte(play, *, save_replay=None, progress_window=50, exploration_interval=8):
    return ContexteEntrainement(
        play_match=play,
        simulation=lambda: None,
        policy=PolitiqueReseau,
        network=Modele.initialiser,
        save_replay=save_replay or (lambda replay, descriptive=False: (1, "1.json")),
        recompense=ConstructionTemps(),
        replay_rank=_replay_rank,
        learning_rate=_learning_rate,
        format_elapsed=lambda seconds: f"{seconds:.2f} s",
        progress_window=progress_window,
        exploration_interval=exploration_interval,
    )


def _play(exploration, validation, *, record=True, opening=None, seen=None):
    def play(_simulation, *, policy, record_frames=True):
        score, duration = validation if policy.rng is None else exploration
        if seen is not None:
            seen.append((policy.rng is not None, policy.random_match))
        if record and policy.rng is not None:
            policy.history.append((np.zeros(INPUT_SIZE, dtype=np.float32), 0, _decision()))
        if opening is not None:
            policy.opening = list(opening)
        return {"score": score, "duree": duration, "score_retour": 0}
    return play


class TrainModelTest(TestCase):
    def test_returns_the_best_validated_match(self):
        context = _contexte(_play((40, 30), (52, 21)))
        model, replay = train_model(context, 1, 7)
        self.assertIsInstance(model, Modele)
        self.assertEqual(replay["score"], 52)
        self.assertEqual(_replay_rank(replay), (52, -21))

    def test_keeps_the_incumbent_when_it_is_not_beaten(self):
        incumbent = Modele.initialiser(np.random.default_rng(1))

        def play(_simulation, *, policy, record_frames=True):
            score = 60 if policy.model is incumbent else 40
            policy.history.append((np.zeros(INPUT_SIZE, dtype=np.float32), 0, _decision()))
            return {"score": score, "duree": 20, "score_retour": 0}

        with patch("src.reseaux.entrainement._training_workers", return_value=1):
            model, replay = train_model(_contexte(play), 1, 7, incumbent)
        self.assertIs(model, incumbent)
        self.assertEqual(replay["score"], 40)

    def test_exploration_follows_the_schedule(self):
        seen = []
        context = _contexte(_play((40, 30), (50, 20), seen=seen))
        with patch("src.reseaux.entrainement._training_workers", return_value=1):
            train_model(context, 8, 7)
        self.assertEqual([flag for random, flag in seen if random], [False] * 7 + [True])

    def test_resumed_training_uses_the_scheduled_learning_rate(self):
        incumbent = Modele.initialiser(np.random.default_rng(7))
        incumbent.training_matches = LEARNING_RATE_HALVING
        rates = []

        def capture(_model, examples, _rng, *, learning_rate):
            rates.append(learning_rate)

        context = _contexte(_play((40, 30), (50, 20)))
        with (patch("src.reseaux.entrainement._training_workers", return_value=1),
              patch.object(Modele, "train", capture)):
            train_model(context, 1, 7, incumbent, resume=True)
            self.assertEqual(set(rates), {LEARNING_RATE / 2})
            rates.clear()
            train_model(context, 1, 7, incumbent, resume=True, learning_rate=0.02)
            self.assertEqual(set(rates), {0.02})
            rates.clear()
            train_model(context, 1, 7, incumbent)
            self.assertEqual(set(rates), {LEARNING_RATE})

    def test_a_match_without_decisions_still_validates_the_initial_weights(self):
        context = _contexte(_play((40, 30), (50, 20), record=False))
        model, replay = train_model(context, 1, 7)
        self.assertEqual(replay["score"], 50)
        self.assertEqual(model.training_matches, 1)

    def test_remembered_opening_is_replayed_in_the_next_generation(self):
        lengths = []

        def capture(_model, examples, _rng, *, learning_rate):
            lengths.append(len(examples))

        context = _contexte(_play((40, 30), (50, 20), opening=(4, 1)))
        with (patch("src.reseaux.entrainement._training_workers", return_value=1),
              patch.object(Modele, "train", capture)):
            model, _ = _train_model(context, 2, 7, None, False, 1, map)
        self.assertEqual(lengths, [1, 2])
        self.assertEqual(model.experience[4, 1][0], (40, -30))

    def test_memory_survives_a_save_and_load(self):
        context = _contexte(_play((40, 30), (50, 20), opening=(4, 1)))
        with patch("src.reseaux.entrainement._training_workers", return_value=1):
            model, _ = train_model(context, 1, 7)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "modele.npz"
            model.save(path)
            loaded = Modele.load(path)
        self.assertEqual(loaded.training_matches, model.training_matches)
        self.assertEqual(loaded.experience[4, 1][0], (40, -30))


class EndlessModelTest(TestCase):
    def test_each_series_saves_its_best_and_restarts_from_scratch(self):
        replays = []

        def save_replay(replay, descriptive=False):
            replays.append(replay)
            if len(replays) == 3:
                raise KeyboardInterrupt
            return len(replays), f"{len(replays)}.json"

        context = _contexte(_play((30, 20), (40, 20)), save_replay=save_replay, progress_window=2)
        output = io.StringIO()
        with (TemporaryDirectory() as folder, patch.object(Modele, "save") as save,
              patch("src.reseaux.entrainement._training_workers", return_value=1),
              redirect_stdout(output)):
            path = Path(folder) / "modele.npz"
            _train_model_endless(context, 7, path, None, resume=False)
        self.assertEqual(len(replays), 4)
        self.assertEqual(save.call_count, 1)
        self.assertEqual(save.call_args.args[0], path)
        self.assertEqual(output.getvalue().count("nouveau réseau aléatoire"), 3)
        self.assertNotIn("reprise du modèle", output.getvalue())


class ApprentissageTest(TestCase):
    def test_learning_rate_halves_every_two_hundred_matches_down_to_a_floor(self):
        self.assertEqual(_learning_rate(0), LEARNING_RATE)
        self.assertEqual(_learning_rate(LEARNING_RATE_HALVING - 1), LEARNING_RATE)
        self.assertEqual(_learning_rate(LEARNING_RATE_HALVING), LEARNING_RATE / 2)

    def test_targets_reward_a_late_point_more_than_finishing_early(self):
        reward = ConstructionTemps()
        early = reward.valeur_match(0, {"score": 3, "duree": 20})
        late = reward.valeur_match(0, {"score": 3, "duree": MATCH_SECONDS - 1})
        self.assertGreater(early, late)
