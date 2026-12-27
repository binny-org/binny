# DES Y1, Y3 and Y6 redshift distributions

The DES redshift tables are extracted from publicly available
Dark Energy Survey (DES) Collaboration cosmology data products.

The extracted tables preserve the original redshift coordinates
and tomographic distribution values without modification.
Normalization is performed by Binny when loading the presets.

Original FITS filenames, SHA-256 checksums and extension names
are recorded in the accompanying YAML metadata.

Release information:

- Y1: https://desdr-server.ncsa.illinois.edu/despublic/y1a1_files/
- Y3: https://desdr-server.ncsa.illinois.edu/despublic/y3a2_files/
- Y6: https://des.ncsa.illinois.edu/releases/y6a2/Y6key-products

Data credit: Dark Energy Survey (DES) Collaboration.

The Y1 and Y3 FITS products are retrieved directly from the
DES public data server. The Y6 FITS product is retrieved from
a pinned revision of the CosmoSIS standard library.

The original FITS products are not distributed with Binny.

The original FITS products can be retrieved using
`binny.surveys.download_des_data`. The extraction procedure
is provided in `binny.surveys.scripts.extract_des_nz`.

## Parent distribution calibration

For Y6 sources, the appropriate relative tomographic population
weights are the sums of statistical shear weights multiplied by
shear responses within each bin.

The Y3 and Y6 source calibrations use bin conditionalization.
A weighted reconstruction from calibrated tomographic distributions
therefore need not reproduce a directly calibrated non-tomographic
parent distribution.

See [Yin et al.](https://arxiv.org/abs/2510.23566).

The Y6 population weights and directly calibrated source parent
distribution are not currently included in Binny. The interpretation
of the Y1 and Y3 FITS NGAL headers remains unverified.

## Data licensing and attribution

See [LICENSING.md](LICENSING.md) and
[ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md).
