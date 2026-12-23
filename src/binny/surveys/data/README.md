# Survey data provenance

The Binny software license does not automatically apply to third-party
survey data distributed with the package.

## DESI DR1

Binny distributes all 12 official redshift-distribution tables from
DESI DR1, Iron spectroscopic production, LSS catalogue version v1.5.

The original filenames and file contents are preserved under
`desi/dr1/v1.5/`.

Official release documentation:
https://data.desi.lbl.gov/doc/releases/dr1/

Original catalogue directory:
https://data.desi.lbl.gov/public/dr1/survey/catalogs/dr1/LSS/iron/LSScats/v1.5/

Data credit: Dark Energy Spectroscopic Instrument (DESI) Collaboration.

The DESI DR1 data are licensed under CC BY 4.0:
https://creativecommons.org/licenses/by/4.0/

Citation and acknowledgment requirements:
https://data.desi.lbl.gov/doc/acknowledgments/

### File integrity

| Original filename | SHA-256 |
| --- | --- |
| `BGS_ANY_NGC_nz.txt` | `1654453f2b481a979095e2c952272ecce3861042f895416781d4504511df0141` |
| `BGS_ANY_SGC_nz.txt` | `e6c04a240c973e9184653850c4c826c39629db6e2a09fb1c8091e993818d1690` |
| `BGS_BRIGHT-21.5_NGC_nz.txt` | `bae3d1571be58e3ba476ee7afd3b48d09219679b17ccc3a973058b1a9f4eb4b0` |
| `BGS_BRIGHT-21.5_SGC_nz.txt` | `e3be13fa2234fb181fee1e17c9061239b9c5c413febad4e4cf5b10c3c09c5d3b` |
| `BGS_BRIGHT_NGC_nz.txt` | `28de65876c5a08ace1ffbf4c983b26508039e5e43c1e4fc50f9e20e3bb330d14` |
| `BGS_BRIGHT_SGC_nz.txt` | `37be3cf39f5bcd5850e4553f85550eccb9b0ba3a3588d3644c96302c57978087` |
| `ELG_LOPnotqso_NGC_nz.txt` | `fc4efcca3ead9176a37786d095ff88f03303a764b01b23b7304477a2f8d6f9c7` |
| `ELG_LOPnotqso_SGC_nz.txt` | `bd854d93b26629f32a0a1a794517af62ec2d26c69ad36d02d703f25c32d6fa2e` |
| `LRG_NGC_nz.txt` | `0f9ab616e5e136adc6ddad448ba2067e407adbfac9ecb51f4fa315fb94d24677` |
| `LRG_SGC_nz.txt` | `529a1db9ef43bd68790c0a84450f014f08e5af4a049ddabca8aa26f5efca7a3f` |
| `QSO_NGC_nz.txt` | `853fa9c56bbfdd659373d216bc1c9fc2ce4365fa9babddd3850ee4135c529505` |
| `QSO_SGC_nz.txt` | `80608da63516ac0afbf704a1e073611c2c5bb75232785ea13f67d369a0e3b357` |

## DES Y1, Y3 and Y6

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

Data-use, citation and acknowledgment information:

- https://des.ncsa.illinois.edu/thanks
- https://www.darkenergysurvey.org/the-des-project/data-access/
- https://www.darkenergysurvey.org/collaboration-and-sponsors/

Users publishing research based on these distributions should
cite the corresponding DES analysis papers and include the
official DES acknowledgment.

The Y1 and Y3 FITS products are retrieved directly from the
DES public data server. The Y6 FITS product is retrieved from
a pinned revision of the CosmoSIS standard library.

The original FITS products are not distributed with Binny.

Users should consult the corresponding official release pages
for applicable data-use, citation, acknowledgment and
redistribution conditions.

Redistribution permissions for the extracted tables have not
yet been independently verified. The Binny software license
does not grant additional rights over DES data.

The original FITS products can be retrieved using
`binny.surveys.download_des_data`. The extraction procedure
is provided in `binny.surveys.scripts.extract_des_nz`.

## LSST DP2

The file `lsst_dp2_nz_degraded_r24p5_masked.txt` is a derived redshift
distribution for a magnitude-selected and masked sample.

Its provenance and redistribution permissions are under review.
No additional redistribution permission is granted by Binny.


### DES acknowledgments and redistribution

The full DES archival-data acknowledgment and CosmoSIS attribution
are provided in [des/ACKNOWLEDGMENTS.md](des/ACKNOWLEDGMENTS.md).

The applicable data-use and redistribution status is documented in
[des/LICENSING.md](des/LICENSING.md).

The Y6 product was publicly released through
[CosmoSIS standard library PR #248](https://github.com/cosmosis-developers/cosmosis-standard-library/pull/248).

Binny's MIT software license does not establish licensing terms
for third-party survey data.

### DES parent distribution calibration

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


## KiDS

The KiDS source redshift distributions are extracted from the
official KiDS-450, KiDS+VIKING-450, KiDS-1000, enhanced KiDS-1000
(vdB22), and KiDS-Legacy cosmic shear data releases.

The original archives are not distributed with Binny.

The KiDS data products are licensed under CC BY 4.0:

- https://creativecommons.org/licenses/by/4.0/
- https://kids.strw.leidenuniv.nl/acknowledgements.php

See [KiDS licensing](kids/LICENSING.md) and
[KiDS acknowledgments](kids/ACKNOWLEDGMENTS.md) for attribution,
scientific references and applicable redistribution conditions.
