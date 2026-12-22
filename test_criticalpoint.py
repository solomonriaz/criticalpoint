from itertools import product

import numpy as np
import pytest

from criticalpoint import (
    EXACT_2D,
    Magnet,
    average,
    binder,
    clusters,
    crossing,
    exact_energy,
    memory,
    reweigh,
)

STATES = np.array(list(product([-1, 1], repeat=16)), dtype=np.int8).reshape(-1, 4, 4)
ENERGY = -sum((STATES * np.roll(STATES, 1, axis)).sum(axis=(1, 2), dtype=int) for axis in (1, 2))
MAGNET = STATES.sum(axis=(1, 2), dtype=int)


def chances(temperature):
    """How likely every one of the 65,536 states of a small lattice is."""
    weight = np.exp(-ENERGY / temperature)
    return weight / weight.sum()


def test_clusters_against_a_simple_search():
    rng = np.random.default_rng(0)
    for _ in range(60):
        n = int(rng.integers(1, 60))
        a, b = rng.integers(0, n, (2, int(rng.integers(0, 80))))
        neighbours = {i: set() for i in range(n)}
        for x, y in zip(a, b):
            neighbours[x].add(y)
            neighbours[y].add(x)
        label, true = clusters(n, a, b), np.full(n, -1)
        for start in range(n):
            todo = [start] if true[start] < 0 else []
            while todo:
                here = todo.pop()
                if true[here] < 0:
                    true[here] = start
                    todo += neighbours[here]
        assert np.array_equal(label, true)


def test_a_long_chain():
    n = 5000
    order = np.random.default_rng(1).permutation(n)
    assert len(set(clusters(n, order[:-1], order[1:]))) == 1


@pytest.mark.parametrize("single", [True, False])
@pytest.mark.parametrize("temperature", [1.8, EXACT_2D, 4.0])
def test_every_state_is_as_likely_as_it_should_be(single, temperature):
    """Counts pairs of energy and magnetization, and compares them with all states of the lattice."""
    magnet = Magnet((4, 4), temperature, copies=4000, seed=3)
    energies, magnets = magnet.run(60, warm_up=300 if single else 60, single=single)
    energies, magnets = energies[::12].ravel(), np.abs(magnets[::12]).ravel()
    exact = chances(temperature)
    for energy, size in {(e, abs(m)) for e, m in zip(ENERGY, MAGNET)}:
        chance = exact[(ENERGY == energy) & (np.abs(MAGNET) == size)].sum()
        found = ((energies == energy) & (magnets == size)).mean()
        assert abs(found - chance) < 5 * np.sqrt(chance / len(energies)) + 2e-4


@pytest.mark.parametrize("temperature", [1.2, 2.0, EXACT_2D, 2.6, 5.0])
def test_the_exact_energy(temperature):
    assert exact_energy(4, 4, temperature) == pytest.approx(
        (ENERGY * chances(temperature)).sum(), rel=1e-6
    )
    assert exact_energy(8, 6, temperature) == pytest.approx(
        exact_energy(6, 8, temperature), rel=1e-6
    )


def test_the_energy_of_a_larger_lattice():
    for temperature in (2.0, EXACT_2D, 2.6):
        energies, _ = Magnet((16, 24), temperature, copies=50, seed=1).run(600, warm_up=100)
        mean, error = average(energies)
        assert abs(mean - exact_energy(16, 24, temperature)) < 4 * error


def test_diagonal_stripes_do_not_last():
    magnet = Magnet((4, 4), 1.8, copies=100)
    magnet.spins[:] = [[-1, -1, 1, 1], [1, -1, -1, 1], [1, 1, -1, -1], [-1, 1, 1, -1]]
    magnet.run(100, single=True)
    assert (magnet.energy() == 0).sum() < 5


def test_three_dimensions():
    """There is no formula, but both ways have to agree."""
    results = [
        average(Magnet((4, 6, 4), 4.6, copies=100, seed=2).run(1500, 300, single)[0])
        for single in (True, False)
    ]
    assert abs(results[0][0] - results[1][0]) < 4 * np.hypot(results[0][1], results[1][1])


def test_energy_and_magnetization_are_counted_right():
    magnet = Magnet((4, 4), 2.0, copies=len(STATES))
    magnet.spins = STATES
    assert np.array_equal(magnet.energy(), ENERGY)
    assert np.array_equal(magnet.magnetization(), MAGNET)


def test_memory():
    """A random walk that forgets a known share in every step."""
    rng = np.random.default_rng(0)
    for keep in (0.0, 0.5, 0.95):
        x = np.zeros((4000, 40))
        x[0] = rng.normal(size=40) / np.sqrt(1 - keep**2)
        for i in range(1, len(x)):
            x[i] = keep * x[i - 1] + rng.normal(size=40)
        assert memory(x) == pytest.approx(0.5 * (1 + keep) / (1 - keep), rel=0.08)


def test_the_error_of_an_average():
    rng = np.random.default_rng(5)
    off = []
    for _ in range(300):
        x = np.zeros(2000)
        for i in range(1, len(x)):
            x[i] = 0.9 * x[i - 1] + rng.normal()
        mean, error = average(x)
        off.append(mean / error)
    assert np.std(off) == pytest.approx(1, abs=0.2)


def test_reweighing():
    here, there = 2.4, 2.2
    rng = np.random.default_rng(0)
    drawn = rng.choice(len(STATES), 400_000, p=chances(here))
    found = reweigh(ENERGY[drawn], np.abs(MAGNET[drawn]), here, there)
    assert found == pytest.approx((np.abs(MAGNET) * chances(there)).sum(), rel=0.01)


def test_the_number_of_binder():
    order, chaos = np.array([5, -5, 5, 5]), np.random.default_rng(0).normal(size=1_000_000)
    assert binder(np.zeros(4), order, 1, 1) == pytest.approx(1)
    assert binder(np.zeros(len(chaos)), chaos, 1, 1) == pytest.approx(0, abs=0.01)


def test_finding_the_critical_temperature():
    runs = [Magnet((n, n), 2.3, copies=60, seed=n).run(1500, 100) for n in (12, 24)]
    assert crossing(*runs, here=2.3) == pytest.approx(EXACT_2D, abs=0.02)
    far = [Magnet((n, n), 3.0, copies=20, seed=n).run(200, 50) for n in (12, 24)]
    with pytest.raises(ValueError, match="no crossing"):
        crossing(*far, here=3.0)


def test_shapes_that_do_not_work():
    with pytest.raises(ValueError, match="even"):
        Magnet((5, 4), 2.0)
