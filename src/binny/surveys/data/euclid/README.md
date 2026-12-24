# Euclid simulation benchmark redshift distributions

This directory contains simulation-based tomographic redshift
distributions published for the Cosmology Likelihood for Observables
in Euclid (CLOE) software.

These products are distinct from observational Euclid data releases.
Binny is an independent scientific software project and is not endorsed
by the Euclid Consortium.

## DR1-like benchmark

- Creator: Guadalupe Cañas-Herrera (Leiden Observatory).
- Dataset: cloelib v0.11 + cloelike v0.3 profiling against pyccl,
  CosmoSIS and CLOE v2.1.
- DOI: https://doi.org/10.5281/zenodo.23480065
- License: CC BY 4.0.
- Original archive: time_profiling_data_v1.tar.gz.
- Original archive member: nz/nz_example.fits.
- FITS extension: BIN_INFO.
- Number of tomographic bins: 6.

The original archive and FITS file SHA-256 checksums are recorded in
the accompanying metadata.

Binny converts the FITS vectors into a text table with explicit
redshift histogram edges and centres. The grid has a spacing of
0.002 and extends from redshift 0 to 6.

The histogram centres were validated against the released mean
redshifts. The original distribution values are preserved.

The euclidlib implementation was also consulted:
https://github.com/euclidlib/euclidlib/tree/489007ea6f6654ab46c5e16c50f3b020784e3ea5

The original histogram sums are not interpreted as physical galaxy
number densities.

## DR3-like benchmark

- Creators: Vincenzo Fabrizio Cardone, Andrea Pezzotta,
  Davide Sciotti and Isaac Tutusaus.
- Dataset: v2.0.2 data for MCMC runs.
- DOI: https://doi.org/10.5281/zenodo.10212464
- License: CC BY 4.0.
- Original distributions: nzTabSPV3.dat.
- Original nuisance parameters: nuiTabSPV3.dat.
- Number of tomographic bins: 13.

Binny preserves the original redshift grid and numerical distribution
values, and records the published nuisance parameter table in YAML.

The nuisance parameter column descriptions follow the upstream
Zenodo record. The released distributions are not modified using
these parameters.

The distributions were also compared with the resampled FITS
representation distributed in the October 2026 CLOE benchmark dataset.

## Scientific references

- Euclid Collaboration, Cardone et al. (2026),
  Cosmology Likelihood for Observables in Euclid (CLOE).
  1. Theoretical recipe:
  https://arxiv.org/abs/2510.09118
- Euclid Collaboration, Castander et al. (2025),
  The Flagship galaxy mock catalogue:
  https://doi.org/10.1051/0004-6361/202450853
- Euclid Collaboration, CLOE code implementation:
  https://arxiv.org/abs/2603.22475

## License and attribution

The redistributed data and their derived representations retain
the Creative Commons Attribution 4.0 International license:

https://creativecommons.org/licenses/by/4.0/

Please cite the respective original datasets, acknowledge their
creators and cite the relevant Euclid Collaboration publications
when using these distributions.

Binny's software license is separate from the license of these data.
