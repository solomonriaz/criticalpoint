"""Measures how long both ways remember, and compares with everything that is known exactly. Writes
results.json and picture.png."""

import json
import struct
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise

import numpy as np

from criticalpoint import EXACT_2D, Magnet, average, crossing, exact_energy, memory

BEST_3D = 1 / 0.221654626  # Ferrenberg, Xu and Landau, 2018


def copies_of(size, dimensions=2, places=150_000):
    """How many lattices are simulated at the same time. Large ones get fewer copies."""
    return int(np.clip(places // size**dimensions, 4, 32))


def forget(job):
    """Sweeps until the squared magnetization is forgotten."""
    size, single, temperature = job
    magnet = Magnet((size, size), temperature, 16 if single else copies_of(size), seed=size)
    for _ in range(200):
        magnet.flip_clusters()  # so that both start from states that are typical
    sweeps = 400 * size if single and temperature == EXACT_2D else 1000
    sweep, squares = magnet.flip if single else magnet.flip_clusters, []
    begin = time.perf_counter()
    for _ in range(sweeps):
        sweep()
        squares.append((magnet.magnetization() / size**2) ** 2)
    seconds = time.perf_counter() - begin
    squares = np.array(squares)
    halves = [memory(squares[:, ::2]), memory(squares[:, 1::2])]
    return {
        "sweeps": round(memory(squares), 1),
        "error": round(abs(halves[0] - halves[1]) / 2, 1),
        "ns for each place": round(seconds / sweeps / squares.shape[1] / size**2 * 1e9, 1),
    }


def energy(job):
    size, temperature = job
    energies, _ = Magnet((size, size), temperature, copies_of(size), seed=size + 1).run(1000, 150)
    mean, error = average(energies / size**2)
    exact = exact_energy(size, size, temperature) / size**2
    return mean, error, exact


def sizes(size):
    """The order that is left at the critical temperature."""
    _, magnets = Magnet((size, size), EXACT_2D, copies_of(size), seed=size + 2).run(1500, 150)
    share = np.abs(magnets) / size**2
    return average(share), average(share**2)


def critical(job):
    """A run for the search of the critical temperature. It does not know the answer."""
    shape, temperature = job
    return Magnet(shape, temperature, copies_of(shape[0], len(shape)), seed=7).run(2000, 150)


def with_error(small, large, here):
    """The crossing, and its error from leaving out one part of the copies after the other."""
    without = []
    for part in range(4):
        keep = [np.arange(run[0].shape[1]) % 4 != part for run in (small, large)]
        without.append(
            crossing(*(tuple(v[:, k] for v in run) for run, k in zip((small, large), keep)), here)
        )
    return [round(crossing(small, large, here), 4), round(float(np.std(without) * np.sqrt(3)), 4)]


def slope(x, y, error):
    """The power with which y grows with x, and its error."""
    x, y, w = np.log(x), np.log(y), (np.array(y) / np.array(error)) ** 2
    x = x - (w * x).sum() / w.sum()
    return float((w * x * y).sum() / (w * x * x).sum()), float(1 / np.sqrt((w * x * x).sum()))


def save(path, gray):
    rows = b"".join(b"\0" + row.tobytes() for row in gray.astype(np.uint8))
    part = lambda name, data: (
        struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
    )
    head = struct.pack(">IIBBBBB", gray.shape[1], gray.shape[0], 8, 0, 0, 0, 0)
    with open(path, "wb") as file:
        file.write(
            b"\x89PNG\r\n\x1a\n"
            + part(b"IHDR", head)
            + part(b"IDAT", zlib.compress(rows, 9))
            + part(b"IEND", b"")
        )


if __name__ == "__main__":
    single, cluster = [8, 16, 32, 64], [8, 16, 32, 64, 128, 256]
    memories = [(n, True, EXACT_2D) for n in reversed(single)]
    memories += [(n, False, EXACT_2D) for n in cluster]
    away = [(64, kind, t) for t in (1.8, 3.5) for kind in (True, False)]
    energies = [(n, t) for n in (16, 32, 64, 128) for t in (2.0, EXACT_2D, 2.5)]
    lattices = [16, 32, 64, 128, 256]
    flat = [((n, n), 2.25) for n in (16, 32, 64, 128)]
    solid = [((n, n, n), 4.5) for n in (8, 12, 16, 24)]
    with ProcessPoolExecutor(8) as pool:
        a = pool.map(forget, memories + away)
        d = pool.map(critical, flat + solid)
        b = pool.map(energy, energies)
        c = pool.map(sizes, lattices)
        times, runs, checks, order = (
            dict(zip(memories + away, a)),
            dict(zip(flat + solid, d)),
            dict(zip(energies, b)),
            list(c),
        )
    results = {
        "memory": {
            "single": {n: times[n, True, EXACT_2D] for n in single},
            "cluster": {n: times[n, False, EXACT_2D] for n in cluster},
        },
        "away": {
            t: {"single": times[64, True, t], "cluster": times[64, False, t]} for t in (1.8, 3.5)
        },
    }
    for name, chosen, kind in (("single", single[1:], True), ("cluster", cluster[1:], False)):
        t = [times[n, kind, EXACT_2D] for n in chosen]
        results["memory"][name + " grows with the power"] = round(
            slope(
                chosen, [v["sweeps"] for v in t], [max(v["error"], 0.03 * v["sweeps"]) for v in t]
            )[0],
            2,
        )
    results["energy"] = [
        {
            "size": n,
            "temperature": round(t, 4),
            "simulated": round(m, 5),
            "error": round(e, 5),
            "exact": round(x, 5),
            "errors off": round((m - x) / e, 1),
        }
        for (n, t), (m, e, x) in checks.items()
    ]
    results["powers"] = {
        name: [
            round(v, 4)
            for v in slope(lattices[1:], [o[i][0] for o in order[1:]], [o[i][1] for o in order[1:]])
        ]
        for i, name in enumerate(("order", "squared order"))
    }
    results["critical temperature"] = {
        "exact in 2D": round(EXACT_2D, 5),
        "best known in 3D": round(BEST_3D, 5),
        "2D": {
            f"{s[0][0]} and {l[0][0]}": with_error(runs[s], runs[l], s[1])
            for s, l in pairwise(flat)
        },
        "3D": {
            f"{solid[i][0][0]} and {solid[j][0][0]}": with_error(
                runs[solid[i]], runs[solid[j]], 4.5
            )
            for i, j in ((0, 2), (1, 3))
        },
    }
    panels = []
    for temperature in (2.0, EXACT_2D, 2.7):
        magnet = Magnet((200, 200), temperature, seed=4)
        for _ in range(300):
            magnet.flip_clusters()
        spins = magnet.spins[0] * (1 if magnet.magnetization()[0] > 0 else -1)
        panels += [np.where(spins > 0, 235, 40), np.full((200, 10), 255)]
    save("picture.png", np.repeat(np.repeat(np.hstack(panels[:-1]), 2, axis=0), 2, axis=1))
    with open("results.json", "w") as file:
        json.dump(results, file, indent=1)
    print(json.dumps(results, indent=1))
