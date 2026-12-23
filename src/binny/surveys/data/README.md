# Survey data provenance

The Binny software license does not automatically apply to third-party
survey data distributed with the package.

## DESI DR1

The following tables originate from the DESI Data Release 1 large-scale
structure catalogues, Iron spectroscopic production, version v1.5.

Official release documentation:
https://data.desi.lbl.gov/doc/releases/dr1/

Catalogue directory:
https://data.desi.lbl.gov/public/dr1/survey/catalogs/dr1/LSS/iron/LSScats/v1.5/

### BGS ANY, Southern Galactic Cap

- Local filename: `desi_bgs_sgc_nz.txt`
- Original filename: `BGS_ANY_SGC_nz.txt`
- SHA-256: `e6c04a240c973e9184653850c4c826c39629db6e2a09fb1c8091e993818d1690`

### LRG, Southern Galactic Cap

- Local filename: `desi_lrg_sgc_nz.txt`
- Original filename: `LRG_SGC_nz.txt`
- SHA-256: `529a1db9ef43bd68790c0a84450f014f08e5af4a049ddabca8aa26f5efca7a3f`

Both files are byte-for-byte identical to the official upstream tables.
Only their filenames have been changed.

The tables contain redshift bin centres, lower and upper redshift
boundaries, comoving number densities, weighted galaxy counts, and
comoving bin volumes.

The DESI DR1 data are licensed under the Creative Commons
Attribution 4.0 International License (CC BY 4.0):

https://creativecommons.org/licenses/by/4.0/

Data credit: Dark Energy Spectroscopic Instrument (DESI) Collaboration.

Users should follow the DESI data release citation, attribution,
and acknowledgment requirements:

https://data.desi.lbl.gov/doc/acknowledgments/

## Legacy DESI distributions

The files `desi_lrg_nz.txt` and `desi_elg_nz.txt` are retained for
reproducibility of existing configurations. Their exact upstream
provenance and redistribution terms have not yet been verified.

## LSST DP2

The file `lsst_dp2_nz_degraded_r24p5_masked.txt` is a derived redshift
distribution for a magnitude-selected and masked sample.

Its provenance and redistribution permissions are under review.
No additional redistribution permission is granted by Binny.
