# FormHMM

[Read the paper (PDF)](paper/FormHMM.pdf) · [LaTeX](paper/FormHMM.tex) · [Supplement](paper/Supplement.md) · [Release v0.1.0](https://github.com/DefyWish/FormHMM/releases/tag/v0.1.0)

**How much of a sonata opening do we need to locate its return?**

FormHMM estimates the starts of the development (D) and recapitulation (R) in symbolic piano movements already known to follow exposition → development → recapitulation. It combines relative section lengths, optional local features and an anchored alignment between the proposed exposition and recapitulation. All reported bar numbers are one-based. The model reads the entire movement.

![Alignment of Mozart K.545, first movement](examples/K545.png)

*A* shows how section durations, local features and alignment jointly locate the development at bar 29 and the recapitulation at bar 42 in Mozart K.545. *B* shows individual bar similarities. *C* traces the optimal path through the remaining scores. *D* enlarges the four gaps at bars 50–53. The path pairs exposition bar 9 with recapitulation bar 54. *E* compares cumulative scores with gaps (sea green) and without them (orange).

## Run the held-out demo

Tested with CPython 3.13.7. From this directory, using a virtual environment if desired, run

```sh
python3 -m pip install -r requirements.txt
python3 formhmm.py --demo 545 --trace path.csv
python3 -m unittest -v
```

The first call includes Numba compilation. The demo refits on the other 15 Mozart movements. It predicts D = 29 and R = 42 with both alignments. The optimal anchored score is 0.633908. Run `python3 formhmm.py --demo 311` to see an inverted recapitulation that the model misses.

## Run the frozen model

```sh
python3 formhmm.py /path/to/sonata05-1.krn --trace path.csv
python3 formhmm.py --fit refitted.json
```

A file argument uses `mozart.json`, fitted on all 16 Mozart movements. The JSON holds state means, shared precision, relative duration statistics and alignment weights. For test accuracy on Mozart use the held-out demo or cross-validation. The two commands are independent. The second writes a fresh set of parameters. The trace always belongs to HSMM_long. The training weights are 2.5 for four bars and 40 for long alignment.

The extractor targets the two Sapp piano corpora. It expects numbered bars starting at 1, a key declaration, `**kern` piano spines followed by a final `**dynam` spine, and no unfolded repeats. It ignores grace notes, unnumbered pickups, held-over ties and dynamics. It does not interpret arbitrary Humdrum layouts. Numbered introduction bars belong to E and the coda to R. It does not classify a work's form or read recordings.

## What changes when we remove local evidence?

Mean absolute boundary error in bars, giving each movement equal weight. The long alignment in all rows uses weight 40. Mozart used nested leave-one-movement-out evaluation. The 13 Beethoven movements used the Mozart fit without training on Beethoven.

| Scoring terms | Mozart D | Mozart R | Beethoven D | Beethoven R |
|---|---:|---:|---:|---:|
| Relative duration and local observations | 2.06 | 3.94 | 8.08 | 13.23 |
| Relative duration and anchored alignment | 1.94 | 0.81 | 9.00 | 1.85 |
| Relative duration, local observations and anchored alignment | 1.56 | 0.81 | 7.92 | 3.23 |

The local observations help D on average. Removing them leaves all 16 Mozart R predictions unchanged and reduces the Beethoven R error. For the full model a four-bar match gives R errors of 0.75 and 6.92. On Beethoven two movements account for 49 of the net 48 bars saved by switching to long alignment. The further comparisons using this same external set are exploratory. K.311 uses R = 79, with the later primary return at 99 treated separately.

## How scoring works

For each legal boundary pair we score three Gaussian relative durations conditional on total length, plus optional Gaussian local observations. The eight descriptors cover local tonal content, pitch-class entropy, change, attack counts, distinct onset counts and range. The shared covariance is shrunk toward its diagonal. The local log score is weighted by 0.25 for overlapping windows.

The alignment uses contour, pitch-class and attack-density similarity with weights 0.5, 0.3 and 0.2. Each movement's off-diagonal 90th percentile sets the zero point. A suffix dynamic program admits a diagonal pair or a gap in either sequence, at 0.5 per gap, with free stopping. The first step must pair both opening bars or take zero. Divide by the average candidate length of E and R. This is an HSMM-style duration score plus a nonlocal alignment term. Its sum is a ranking score, not a calibrated posterior. Exhaustive decoding takes cubic time and quadratic memory in bar count.

## Reproduce

```sh
python3 run.py
python3 compare.py
python3 audit.py
python3 sweep.py
```

`run.py` runs the Mozart models, 99 block perturbations and the two K.311 sensitivity analyses. `compare.py` summarizes paired errors. `audit.py` varies duration and local evidence with common recurrence features. `sweep.py` runs the 1–12 bar scan, 2 × 2 alignment ablation and two-stage comparison. Each weight search minimizes the mean of D and R absolute error over 0, 2.5, 5, 10, 20 and 40, breaking ties toward smaller weights. The long-model optimum reaches the grid edge. The window length scan is descriptive. An optional comparator freezes the exposition length for calculating recurrence evidence, then allows both boundaries to move in the final search.

To include the external corpus, supply the local directory of numbered Beethoven first movements once and rerun the tests, audit and sweep. Then run the transfer script. Input versions are in [DATA.md](DATA.md).

```sh
python3 beethoven.py /path/to/beethoven-piano-sonatas/kern
python3 -m unittest -v
python3 audit.py
python3 sweep.py
python3 transfer.py
```

All empirical scripts write to `recomputed/`. The frozen CSV tables under `results/` remain intact. With no Beethoven file the transfer test skips and the audit and sweep run on Mozart only. `results/Mozart.csv` uses K numbers, `results/Beethoven.csv` uses sonata numbers. Use cv_head4 and cv_long for Mozart, short and long for Beethoven. The older fixed-weight rows and retrospective reversed-return rules are not the primary evaluation.

See [RELATED.md](RELATED.md) for precedent and [DATA.md](DATA.md) for source attribution and terms. The code covers the sonata experiments. The exploratory song supplement includes per-song statistics.

## Cite this version

Xiuyuan Wang (2026). *How much of the opening is enough? Anchored alignment for sonata-form boundary detection.* Research preprint, [FormHMM v0.1.0](https://github.com/DefyWish/FormHMM/releases/tag/v0.1.0). This manuscript has not undergone peer review.

To rebuild the paper, run `pdflatex FormHMM.tex` twice in the `paper` directory.
