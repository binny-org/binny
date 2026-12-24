# SPHEREx forecast provenance

Binny provides reconstructed forecast populations for the
Spectro-Photometer for the History of the Universe, Epoch of
Reionization and Ices Explorer (SPHEREx).

These configurations are theoretical forecasts rather than
calibrated observational catalogue distributions.

## Original specifications

- Repository: https://github.com/SPHEREx/Public-products
- Commit: `05a640c7fd9640696eb02b39f54d14c1a1127bf7`
- Product: `galaxy_density_v28_base_cbe.txt`
- SHA256: `0e793dd9e47fa9b9760f3e21b774e4623eb40bb4943c36c15fb170b472e669b1`

The original product specifies comoving galaxy number densities
and galaxy bias for five redshift-precision populations.

The original data file is not bundled with Binny. Numerical
forecast specifications are recorded in the survey configuration.

## Reconstruction

Binny converts the original comoving densities from
(h/Mpc)^3 to Mpc^-3 and multiplies them by the cosmological
differential comoving volume per unit redshift and solid angle.

Three reconstruction scenarios are available:

- `v28`: piecewise-constant comoving number densities.
- `khek24`: log-cubic reconstruction of the best-precision population.
- `powerfull26`: log-cubic reconstruction with the published
  PowerFull observed-redshift binning prescription.

Log-cubic interpolation uses native interval midpoints and bounded
linear extrapolation in log density.

All configurations use a common reference cosmology based on
the PowerFull forecast.

The original PowerFull HDF5 calibration was unavailable in the
inspected public repository. The reconstructed parent distributions
are therefore not claimed to reproduce that calibration exactly.

## Redshift assignment

Gaussian redshift uncertainties use the upper precision bound
of each population, with zero bias and zero catastrophic outlier
fraction.

The parent angular density is defined before observed-redshift
selection. Galaxies scattered outside the selected redshift
range are not artificially reassigned to the retained bins.

## References

- Dore et al.: https://arxiv.org/abs/1412.4872
- Khek et al.: https://arxiv.org/abs/2212.05760
- PowerFull: https://arxiv.org/abs/2608.18334
- PowerFull implementation: https://github.com/greglukens/PowerFull.jl

See [LICENSING.md](LICENSING.md) for redistribution considerations.
