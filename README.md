# Near-axis quasisymmetry: a minimal solver and an iota–elongation frontier

> **🧪 This is a vibe-coded experiment, not a research contribution.**
> The whole repo — solver, validation, optimization study, README — was built
> in a single conversation with Claude (Fable 5) as a "what can a small AI-assisted
> session produce in fusion research" test. It reimplements an existing published
> method; see [Attribution](#attribution) below for the real research it's built on.
> More context on why: [LinkedIn post](https://www.linkedin.com/posts/nicolas-dolenc_miksi-kirjoitan-t%C3%A4m%C3%A4n-suomeksi-joku-taas-ugcPost-7479625347261612032-xgDN/)

A small, self-contained, **educational** reimplementation of the first-order
near-axis quasisymmetry (QS) construction for stellarators, plus a little
optimization study built on top of it.

> **What this is:** a from-scratch, ~230-line solver (numpy/scipy only) that
> reproduces a published benchmark to 10 significant digits, and a computed
> trade-off frontier between rotational transform and flux-surface elongation
> for 3-field-period quasi-axisymmetric configurations.
>
> **What this is not:** new physics. The method is the Garren–Boozer /
> Landreman–Sengupta construction, and the reference open-source tool
> [`pyQSC`](https://github.com/landreman/pyQSC) already does all of this and
> much more (second order, VMEC output, Mercier stability, coil figures of
> merit, SIMSOPT integration). Landreman's 2022 *Mapping the space of
> quasisymmetric stellarators* mapped this same space at far higher fidelity.
> This repo is a learning exercise and a clean minimal reference.

## The idea in one paragraph

A stellarator confines plasma with a fully 3-D magnetic field made entirely by
external coils. The near-axis expansion turns the search for well-confining
(quasisymmetric) fields into a 1-D ODE along the magnetic axis — the periodic
"sigma equation," a nonlinear eigenvalue problem whose eigenvalue is the
rotational transform `iota`. The axis shape alone fixes how much magnetic twist
you get; the price of twist is elongated flux surfaces, a rough proxy for how
hard the coils will be. This repo solves that ODE and then asks: for a given
elongation budget, how much `iota` can you buy?

## Result

Optimizing 7 shape parameters (etabar + three axis harmonics in R and Z) at
eight elongation caps traces this frontier for nfp = 3 quasi-axisymmetry:

![frontier](figures/frontier.png)

At the elongation of a standard textbook configuration (~2.5), optimization
finds about **3.3× the rotational transform** of that hand-crafted example —
by putting small-amplitude shaping into a higher axis harmonic. (Read this as
a *first-order, on-axis upper bound*: it ignores coil buildability and
second-order field quality, which is exactly where high-harmonic wiggles get
expensive. See "Limitations" below.)

![configs](figures/configs.png)
![surface](figures/surface3d.png)

## Install & run

```bash
pip install -r requirements.txt

python validate.py     # reproduces the published benchmark + convergence
python run_chunk.py 0 8   # runs the frontier study, writes results JSON
python improve.py 1.8 2.0 2.25 2.5 2.75 3.0 3.5 4.0   # cross-seeding polish
python make_figures.py    # regenerates the figures
```

`nae_qs.py` is the whole solver and has no dependencies beyond numpy/scipy.

## Validation

- Circular-axis limit: `iota = 0`, `sigma = 0` exactly; elongation matches the
  analytic `1/etabar^2` to machine precision.
- Benchmark (Landreman & Sengupta 2019, sec. 5.1): reproduces `|iota| = 0.418307`
  and quasi-axisymmetry (normal-vector winding number 0).
- Spectral convergence: `iota` grid-independent to 10 digits by 61 points;
  equation residual ~3e-14.

## Limitations

First-order, on-axis only. Knows nothing about second-order QS quality (B20),
Mercier stability, the aspect-ratio validity limit of the expansion, or coil
buildability. The frontier is an upper bound at first-order fidelity. Natural
next steps (all laptop-scale): add the grad-B scale-length figure of merit,
extend to second order, scan the number of field periods.

## Attribution

This reimplements methods from:

- A. Garren & A. Boozer, *Existence of quasihelically symmetric stellarators*,
  Phys. Fluids B 3, 2822 (1991).
- M. Landreman & W. Sengupta, *Direct construction of optimized stellarator
  shapes. Part 2*, J. Plasma Phys. 85, 905850103 (2019).
- M. Landreman, *Mapping the space of quasisymmetric stellarators using
  optimized near-axis expansion*, J. Plasma Phys. 88, 905880616 (2022).

The reference open-source implementation is `pyQSC`
(https://github.com/landreman/pyQSC). This repo is independent and educational;
it is not affiliated with or endorsed by those authors.

## License

MIT — see [LICENSE](LICENSE).
