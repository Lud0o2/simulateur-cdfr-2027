"""Sélecteurs de candidats interchangeables."""

from .aleatoire import Aleatoire
from .base import Selecteur, choisir
from .epsilon import EpsilonGlouton
from .glouton import Glouton

__all__ = ["Selecteur", "choisir", "Glouton", "Aleatoire", "EpsilonGlouton"]
