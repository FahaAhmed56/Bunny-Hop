"""Bunny Hop: a genetic algorithm that teaches bunnies to reach a carrot.

Each bunny's DNA is a list of STEPS hop directions (angles). Every frame the bunny pushes
in that direction; it stops if it hits a wall, an obstacle or the carrot.

One generation:
  1. simulate      every bunny follows its DNA
  2. fitness       closer to the carrot is better; reaching it is much better (faster = better);
                   bonking into something is penalised
  3. selection     parents are picked by tournament (best of 3 random bunnies)
  4. crossover     a child takes each gene from mum or dad at random
  5. mutation      each gene has a small chance to become a brand-new random direction
  6. elitism       the best bunny is copied unchanged, so progress is never lost

The same world and rules are re-implemented in web/index.html.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

W, H = 400, 400
START = (200.0, 365.0)
CARROT = (200.0, 45.0)
CARROT_R = 14.0
OBSTACLES = [(60, 230, 230, 245), (170, 130, 340, 145)]   # (x1, y1, x2, y2) rectangles
STEPS = 160
PUSH = 0.45
MAX_SPEED = 4.0


@dataclass
class Config:
    pop: int = 60
    mutation: float = 0.02
    tournament: int = 3
    elitism: bool = True


def simulate(dna: np.ndarray, record: bool = False):
    """dna: (P, STEPS) angles. Returns final positions, status, step reached, (paths)."""
    P = len(dna)
    pos = np.tile(np.array(START), (P, 1))
    vel = np.zeros((P, 2))
    alive = np.ones(P, bool)
    status = np.zeros(P, int)            # 0 = still hopping, 1 = got the carrot, 2 = bonked
    reached = np.full(P, STEPS)
    paths = [pos.copy()] if record else None
    for t in range(STEPS):
        acc = PUSH * np.stack([np.cos(dna[:, t]), np.sin(dna[:, t])], axis=1)
        vel[alive] += acc[alive]
        speed = np.linalg.norm(vel, axis=1, keepdims=True)
        vel = np.where(speed > MAX_SPEED, vel / np.maximum(speed, 1e-9) * MAX_SPEED, vel)
        pos[alive] += vel[alive]
        x, y = pos[:, 0], pos[:, 1]
        hit = (x < 0) | (x > W) | (y < 0) | (y > H)
        for x1, y1, x2, y2 in OBSTACLES:
            hit |= (x > x1) & (x < x2) & (y > y1) & (y < y2)
        got = np.hypot(x - CARROT[0], y - CARROT[1]) < CARROT_R
        new_got = alive & got
        new_hit = alive & hit & ~got
        status[new_got], reached[new_got] = 1, t
        status[new_hit] = 2
        alive &= ~(new_got | new_hit)
        if record:
            paths.append(pos.copy())
        if not alive.any():
            break
    return pos, status, reached, (np.stack(paths, 1) if record else None)


def fitness(pos, status, reached) -> np.ndarray:
    d = np.hypot(pos[:, 0] - CARROT[0], pos[:, 1] - CARROT[1])
    f = 1.0 / (1.0 + d) ** 2
    f = np.where(status == 1, 1.0 + (STEPS - reached) / STEPS, f)   # got it: 1..2, faster is better
    f = np.where(status == 2, f * 0.1, f)                          # bonked: big penalty
    return f


def next_generation(dna, fit, cfg: Config, rng: np.random.Generator) -> np.ndarray:
    P = len(dna)

    def pick():
        idx = rng.integers(0, P, cfg.tournament)
        return dna[idx[np.argmax(fit[idx])]]

    kids = []
    if cfg.elitism:
        kids.append(dna[np.argmax(fit)].copy())
    while len(kids) < P:
        a, b = pick(), pick()
        mask = rng.random(STEPS) < 0.5
        child = np.where(mask, a, b)
        mut = rng.random(STEPS) < cfg.mutation
        child = np.where(mut, rng.uniform(0, 2 * np.pi, STEPS), child)
        kids.append(child)
    return np.array(kids)


def evolve(generations: int = 60, cfg: Config | None = None, seed: int = 0, keep_paths=()):
    cfg = cfg or Config()
    rng = np.random.default_rng(seed)
    dna = rng.uniform(0, 2 * np.pi, (cfg.pop, STEPS))
    hist = {"best": [], "mean": [], "success": [], "bonked": [], "best_dna": [], "paths": {}}
    for g in range(1, generations + 1):
        pos, status, reached, paths = simulate(dna, record=g in keep_paths)
        fit = fitness(pos, status, reached)
        hist["best"].append(float(fit.max()))
        hist["mean"].append(float(fit.mean()))
        hist["success"].append(float((status == 1).mean()))
        hist["bonked"].append(float((status == 2).mean()))
        hist["best_dna"].append(dna[np.argmax(fit)].copy())
        if paths is not None:
            hist["paths"][g] = (paths, status)
        dna = next_generation(dna, fit, cfg, rng)
    return hist


def first_success(hist, threshold: float = 0.5):
    """First generation where at least `threshold` of the bunnies reach the carrot."""
    for g, s in enumerate(hist["success"], 1):
        if s >= threshold:
            return g
    return None
