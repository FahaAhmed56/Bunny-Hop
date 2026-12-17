import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evolve import STEPS, Config, evolve, fitness, next_generation, simulate  # noqa: E402


def test_straight_up_bunny_bonks_into_the_obstacle():
    dna = np.full((1, STEPS), -np.pi / 2)            # always hop straight up
    pos, status, _, _ = simulate(dna)
    assert status[0] == 2 and 130 < pos[0, 1] < 250  # hits one of the walls on the way


def test_reaching_carrot_beats_any_non_reacher():
    pos = np.array([[200.0, 45.0], [200.0, 60.0]])
    f = fitness(pos, np.array([1, 0]), np.array([100, STEPS]))
    assert f[0] > 1 > f[1]


def test_bonking_is_penalised():
    pos = np.array([[200.0, 200.0], [200.0, 200.0]])
    f = fitness(pos, np.array([0, 2]), np.array([STEPS, STEPS]))
    assert f[1] < f[0]


def test_elitism_keeps_the_best_bunny():
    rng = np.random.default_rng(0)
    dna = rng.uniform(0, 6.28, (10, STEPS))
    fit = np.arange(10.0)
    kids = next_generation(dna, fit, Config(pop=10), rng)
    assert np.array_equal(kids[0], dna[9])


def test_evolution_improves_over_random():
    h = evolve(40, Config(), seed=1)
    assert np.mean(h["mean"][-5:]) > 3 * np.mean(h["mean"][:5])
