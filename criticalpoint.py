"""Simulates magnets at the point where they stop being magnets, without getting stuck there.

In the model of Ising, every place of a lattice has a tiny magnet that points up or down, and
neighbours like to agree. When it gets warmer, there is one temperature at which the order
breaks down. Right there, islands of every size exist, and a simulation that turns one tiny
magnet after the other needs ages to change the large ones. Swendsen and Wang found a way to turn
whole islands at once that still gives exactly the right probabilities.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

EXACT_2D = 2 / np.log(1 + np.sqrt(2))  # the critical temperature of the square lattice, by Onsager


def clusters(count: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Numbers for `count` things, the same for two things if a chain of pairs joins them."""
    label = np.arange(count)
    while len(a):
        a, b = label[a], label[b]
        apart = a != b
        a, b = np.maximum(a, b)[apart], np.minimum(a, b)[apart]
        label[a] = b  # If several pairs want the same, one of them wins and the others come later.
        while True:
            further = label[label]
            if np.array_equal(further, label):
                break
            label = further
    return label


class Magnet:
    """`copies` lattices of the same shape, which are simulated independently at the same time. The
    lattice can have any number of dimensions, and its borders are joined."""

    def __init__(self, shape: Sequence[int], temperature: float, copies: int = 1, seed: int = 0) -> None:  # fmt: skip
        if min(shape) < 4 or any(n % 2 for n in shape):
            raise ValueError("all sides have to be even and at least 4")
        self.shape, self.temperature = tuple(shape), temperature
        self.rng = np.random.default_rng(seed)
        self.spins = self.rng.choice(np.array([-1, 1], dtype=np.int8), (copies, *shape))
        self._axes = range(1, len(shape) + 1)
        places = np.arange(self.spins.size).reshape(self.spins.shape)
        self._next = [np.roll(places, -1, axis).ravel() for axis in self._axes]
        self._color = np.indices(shape).sum(axis=0) % 2 == 0

    def flip(self) -> None:
        """One sweep of Metropolis: every tiny magnet may turn once. In one of twenty cases it is left
        alone although it could turn. Without that, some patterns with diagonal stripes would go
        round in a circle forever, because turning costs nothing there."""
        dimensions = len(self.shape)
        cost = 2 * np.arange(-2 * dimensions, 2 * dimensions + 1)
        chance = (0.95 * np.exp(-np.maximum(cost, 0) / self.temperature)).astype(np.float32)
        for color in (self._color, ~self._color):  # Magnets of one color are no neighbours.
            around = sum(np.roll(self.spins, way, axis) for axis in self._axes for way in (1, -1))
            dice = self.rng.random(self.spins.shape, dtype=np.float32)
            turn = (dice < chance[self.spins * around + 2 * dimensions]) & color
            self.spins = np.where(turn, -self.spins, self.spins)

    def flip_clusters(self) -> None:
        """One sweep of Swendsen and Wang. Neighbours that agree are tied together with a certain
        chance. Then every cluster turns or not, like a coin."""
        flat = self.spins.ravel()
        chance = 1 - np.exp(-2 / self.temperature)
        tied = [np.nonzero((flat == flat[n]) & (self.rng.random(len(flat), dtype=np.float32) < chance))[0] for n in self._next]  # fmt: skip
        a = np.concatenate(tied)
        b = np.concatenate([n[t] for n, t in zip(self._next, tied)])
        coin = self.rng.integers(0, 2, len(flat), dtype=np.int8) * 2 - 1
        self.spins = (flat * coin[clusters(len(flat), a, b)]).reshape(self.spins.shape)

    def energy(self) -> np.ndarray:
        """For each copy, minus the number of pairs that agree plus those that do not."""
        flat = self.spins.ravel()
        return -sum((flat * flat[n]).reshape(len(self.spins), -1).sum(axis=1, dtype=np.int64) for n in self._next)  # fmt: skip

    def magnetization(self) -> np.ndarray:
        """For each copy, the sum of all tiny magnets."""
        return self.spins.reshape(len(self.spins), -1).sum(axis=1, dtype=np.int64)

    def run(self, sweeps: int, warm_up: int = 0, single: bool = False) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """Energies and magnetizations after every sweep: [sweep, copy]."""
        sweep = self.flip if single else self.flip_clusters
        for _ in range(warm_up):
            sweep()
        found = []
        for _ in range(sweeps):
            sweep()
            found.append((self.energy(), self.magnetization()))
        energies, magnets = zip(*found)
        return np.array(energies), np.array(magnets)


def memory(series: np.ndarray) -> float:
    """How many sweeps it takes until a value is forgotten: the integrated autocorrelation time. Two
    times this number of sweeps are worth as much as one independent value. `series` has one row for
    each sweep and one column for each copy."""
    series = np.asarray(series, dtype=float).reshape(len(series), -1)
    series = series - series.mean()
    n = len(series)
    power = np.abs(np.fft.rfft(series, 2 * n, axis=0)) ** 2
    together = np.fft.irfft(power, axis=0)[:n].mean(axis=1) / np.arange(n, 0, -1)
    if together[0] <= 0:
        return 0.5
    sums = np.cumsum(together / together[0]) - 0.5
    enough = np.nonzero(np.arange(n) >= 6 * sums)[0]  # Later values are only noise.
    return float(max(sums[enough[0] if len(enough) else -1], 0.5))


def average(series: np.ndarray) -> tuple[float, float]:
    """The mean and its standard error. Sweeps that are alike count less."""
    return float(np.mean(series)), float(
        np.std(series) * np.sqrt(2 * memory(series) / np.size(series))
    )


def reweigh(energies: np.ndarray, values: np.ndarray, here: float, there: float) -> float:
    """The mean of `values` at another temperature that is close by, without a new simulation. States
    with little energy count more when it gets colder."""
    power = -(1 / there - 1 / here) * (energies - energies.mean())
    weight = np.exp(power - power.max())
    return float((values * weight).sum() / weight.sum())


def binder(energies: np.ndarray, magnets: np.ndarray, here: float, there: float) -> float:
    """A number that hardly depends on the size of the lattice at the critical temperature. It is 1 in
    perfect order and 0 without any."""
    m = magnets / np.abs(magnets).max()
    square, fourth = (reweigh(energies, m**k, here, there) for k in (2, 4))
    return 1.5 - fourth / (2 * square**2)


def crossing(small: tuple[np.ndarray, np.ndarray], large: tuple[np.ndarray, np.ndarray], here: float) -> float:  # fmt: skip
    """The temperature at which two lattices have the same `binder`, from runs at `here`. It has to be
    close by, because states that are typical for other temperatures do not turn up in the runs."""
    reach = 2 / float(large[0].std())
    low, high = 1 / (1 / here + reach), 1 / (1 / here - reach)
    gap = lambda t: binder(*small, here, t) - binder(*large, here, t)
    if gap(low) > 0 or gap(high) < 0:
        raise ValueError(f"there is no crossing between {low:.4f} and {high:.4f}")
    for _ in range(40):  # Below, the large lattice has more order, and above it has less.
        middle = (low + high) / 2
        low, high = (middle, high) if gap(middle) < 0 else (low, middle)
    return (low + high) / 2


def exact_energy(rows: int, columns: int, temperature: float) -> float:
    """The mean energy of a square lattice with joined borders, without any simulation. Kaufman found
    this formula in 1949."""

    def log_of_sum(k: float) -> float:
        def angle(i: np.ndarray) -> np.ndarray:
            return np.arccosh(np.cosh(2 * k) / np.tanh(2 * k) - np.cos(np.pi * i / rows))

        odd, even = angle(2 * np.arange(rows) + 1), angle(2 * np.arange(rows))
        even[0] = 2 * k + np.log(np.tanh(k))  # This one changes its sign at the critical point.
        half = columns / 2
        parts, signs = [], []
        for angles in (odd, even):
            size = np.abs(angles) * half
            sign = np.prod(np.sign(angles))
            parts += [(size + np.log1p(np.exp(-2 * size))).sum(), (size + np.log(-np.expm1(-2 * size) + 1e-300)).sum()]  # fmt: skip
            signs += [1.0, sign]
        top = max(parts)
        total = sum(s * np.exp(p - top) for s, p in zip(signs, parts))
        return rows * columns / 2 * np.log(2 * np.sinh(2 * k)) + top + np.log(total)

    k, h = 1 / temperature, 1e-5
    return -(log_of_sum(k + h) - log_of_sum(k - h)) / (2 * h)
