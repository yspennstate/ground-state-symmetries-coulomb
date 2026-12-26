# Ground-state symmetries of Coulomb atoms and periodic electron gases

Yitzchak Shmalo

[Paper (PDF)](main.pdf)

## Abstract

For fixed electron number N, we prove that the symmetry types of unrestricted atomic Hartree-Fock ground states change only finitely often on Z >= N-1+eps, for each eps > 0. This holds jointly for one-body matrices and charge densities. A finite angular cutoff detects the spatial symmetry of every such density. In a neutral Coulomb-Dirac model on the unit three-torus with two identical spin populations, arbitrarily long runs of consecutive open shells force nonuniform ground densities at all positive couplings. Other arbitrarily long runs force uniform ground densities at weak coupling. We obtain the atomic result by comparing global minima in finite analytic families, including at inverse charge zero. For the periodic problem we estimate the energy gained by mixing different shells, with an error proportional to that gain. The estimate also gives the displacement of a discontinuous symmetry transition.

## Files

- `main.tex` and the files it inputs: LaTeX source. Build with `pdflatex main.tex`, run three times.
- `code/figures.py`: computes the plotted series in `data/` and draws the figures in `figures/`. Needs Python 3 with NumPy, SciPy and Matplotlib.
- `code/verify.py`: independent numerical checks of the series in `data/`. Run with assertions enabled.

The numerical checks illustrate the statements and do not replace the proofs.

See also the [Math Brain repository](https://github.com/yspennstate/math-brain-public), the [Brain framework](https://github.com/yspennstate/brain-framework-public) and the [Math Brain research atlas](https://yspennstate.github.io/math-brain/).

DOI: [10.5281/zenodo.25665574](https://doi.org/10.5281/zenodo.25665574)
