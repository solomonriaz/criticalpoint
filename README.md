# criticalpoint

[![tests](https://github.com/solomonriaz/criticalpoint/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/criticalpoint/actions/workflows/tests.yml)

![Three lattices. Cold: nearly all magnets agree. Critical: islands of every size. Warm: only small islands](picture.png)

`criticalpoint` simulates a magnet at the temperature at which it stops being one. The usual simulation nearly stands still there. On a lattice of 64 × 64 tiny magnets, it needs 181 sweeps until it has forgotten where it was. This one turns whole islands at once and needs 4.4. From its runs, the critical temperature in three dimensions comes out as 4.5145 ± 0.0015. The best known value is 4.51152.

```python
from criticalpoint import EXACT_2D, Magnet, average, exact_energy, memory

magnet = Magnet((32, 32), EXACT_2D, copies=16, seed=1)
energies, magnets = magnet.run(sweeps=1000, warm_up=100)
mean, error = average(energies / 32**2)
print(f"energy {mean:.4f}, error {error:.4f}, exact {exact_energy(32, 32, EXACT_2D) / 32**2:.4f}")
print(f"forgotten after {memory(magnets**2):.1f} sweeps")

energies, magnets = magnet.run(sweeps=4000, single=True)
print(f"one after the other: {memory(magnets**2):.1f} sweeps")
```

```
energy -1.4352, error 0.0023, exact -1.4337
forgotten after 3.9 sweeps
one after the other: 43.6 sweeps
```

## Inspired by xAI

xAI was founded to [understand the true nature of the universe](https://techcrunch.com/2023/07/12/elon-musk-wants-to-build-ai-to-understand-the-true-nature-of-the-universe/). One of the nicest things we know about it is that very different systems behave in the same way when they are about to change. Water at the point where liquid and steam become one thing follows the same laws as certain magnets at the point where they lose their order. This is the simplest model that shows it, and I wanted to measure it myself.

This is an independent project. It is not affiliated with xAI.

## How it works

**The model.** Every place of a lattice has a tiny magnet that points up or down. Neighbours like to agree, and heat disturbs them. This is the model of Ising.

**The problem.** Usually, a simulation goes through the lattice and turns one tiny magnet after the other, each with the right chance. At the critical temperature there are islands of every size. A large island only shrinks or grows at its border, so it takes very long until it is gone.

**The trick.** [Swendsen and Wang](https://doi.org/10.1103/PhysRevLett.58.86) tie neighbours that agree together, each pair with a chance of 1 - exp(-2 / temperature). Then every group that hangs together turns or not, like a coin. One can prove that this gives exactly the right probabilities.

**The critical temperature.** Runs at one temperature also tell what happens at others that are close by, because the chances of all states are known ([Ferrenberg and Swendsen](https://doi.org/10.1103/PhysRevLett.61.2635)). There is a number, found by Binder, that is nearly the same for lattices of every size at the critical temperature. Below it, the larger lattice has the larger number, and above it the smaller one. So the program looks for the temperature at which two sizes agree.

**The check.** In two dimensions, the energy of a lattice of any size can be computed exactly. [Kaufman](https://doi.org/10.1103/PhysRev.76.1232) found the formula in 1949, and `exact_energy` contains it.

## Results

From `results.json`, written by `python benchmark.py`.

The first table shows how many sweeps it takes at the critical temperature until the order of the lattice is forgotten.

| Size | One after the other | Whole islands |
| --- | --- | --- |
| 8 × 8 | 3.4 ± 0.1 | 2.4 ± 0.1 |
| 16 × 16 | 10.3 ± 0.1 | 3.0 ± 0.1 |
| 32 × 32 | 47.9 ± 2.2 | 3.5 ± 0.0 |
| 64 × 64 | 180.9 ± 15.7 | 4.4 ± 0.0 |
| 128 × 128 | not measured | 4.8 ± 1.0 |
| 256 × 256 | not measured | 3.3 ± 0.3 |

One after the other, the number grows with the size to the power of 2.13. With whole islands, the power is 0.17. A sweep with islands takes about 5 times longer, so on 64 × 64 the whole gain is a factor of about 9. It gets larger with the size.

These are the energies for each place, compared with the exact formula.

| Size | Temperature | Simulated | Exact | Standard errors off |
| --- | --- | --- | --- | --- |
| 16 × 16 | 2.0 | -1.7446 ± 0.0013 | -1.7455 | 0.7 |
| 16 × 16 | 2.2692 | -1.4547 ± 0.0024 | -1.4531 | 0.7 |
| 16 × 16 | 2.5 | -1.1302 ± 0.0020 | -1.1313 | 0.6 |
| 32 × 32 | 2.0 | -1.7458 ± 0.0006 | -1.7456 | 0.3 |
| 32 × 32 | 2.2692 | -1.4312 ± 0.0015 | -1.4337 | 1.6 |
| 32 × 32 | 2.5 | -1.1075 ± 0.0009 | -1.1073 | 0.3 |
| 64 × 64 | 2.0 | -1.7456 ± 0.0003 | -1.7456 | 0.2 |
| 64 × 64 | 2.2692 | -1.4240 ± 0.0009 | -1.4239 | 0.0 |
| 64 × 64 | 2.5 | -1.1064 ± 0.0004 | -1.1061 | 0.9 |
| 128 × 128 | 2.0 | -1.7460 ± 0.0003 | -1.7456 | 1.5 |
| 128 × 128 | 2.2692 | -1.4199 ± 0.0010 | -1.4191 | 0.8 |
| 128 × 128 | 2.5 | -1.1067 ± 0.0004 | -1.1061 | 1.5 |

At the critical temperature, the order falls with the size to the power of -0.1215 ± 0.0039, and its square to the power of -0.2453 ± 0.0062. The exact powers are -0.125 and -0.25.

| Lattices | Critical temperature | Right value |
| --- | --- | --- |
| 16² and 32² | 2.2690 ± 0.0031 | 2.2692 |
| 32² and 64² | 2.2724 ± 0.0033 | 2.2692 |
| 64² and 128² | 2.2718 ± 0.0031 | 2.2692 |
| 8³ and 16³ | 4.5079 ± 0.0036 | 4.5115 |
| 12³ and 24³ | 4.5145 ± 0.0015 | 4.5115 |

The value for two dimensions was found by Onsager. The one for three dimensions is from [Ferrenberg, Xu and Landau](https://arxiv.org/abs/1806.03558), who used much larger lattices. No exact one is known.

## A mistake that a test found

A lattice of 4 × 4 has 65,536 states, so all of their probabilities can be written down. A test compares the simulation with this list. It showed that turning one magnet after the other in the pattern of a chessboard was wrong. Some states with diagonal stripes went round in a circle forever, because turning costs nothing there and every magnet turned every time. Now a magnet is left alone in one of twenty cases, and the test passes.

## Where it fails

- The last value for three dimensions is two standard errors away from the best known one. The lattices are small, and small lattices have an error of their own that the ± does not contain.
- The number of sweeps for 256 × 256 is lower than the one for 128 × 128. That cannot be right. The runs were too short to measure it well.
- Whole islands are only worth it close to the critical temperature. At 1.8 and at 3.5, turning one magnet after the other needed 6 times and 1.4 times less computing time for the same result.

## Run it

```
git clone https://github.com/solomonriaz/criticalpoint
cd criticalpoint
pip install -e ".[dev]"
pytest
python benchmark.py
```

## Limitations

There is no magnetic field from outside. With one, the islands would need different chances. All sides of the lattice have to be even, and its borders are joined.

## License

MIT, for the code in this repository.
