# Hyper Suprime-Cam redshift distributions

These data originate from the Hyper Suprime-Cam Subaru Strategic
Program (HSC-SSP) and associated cosmological analyses.

Binny does not claim ownership or authorship of the original data.
The distributions are provided for non-commercial scientific research,
education, reproducibility, and cosmological forecasting.

## HSC Year 1

The source redshift distributions originate from the corrected
HSC Year 1 cosmic shear data release associated with Hamana et al.

- Paper: https://arxiv.org/abs/1906.06041
- Original corrected data:
  https://sci.nao.ac.jp/MEMBER/hamana/HSC16aCSTPCFbugfix/hsc16a_cstpcf_h2020_bugfix.pz
- Original file: `hsc16a_cstpcf_h2020_bugfix.pz`
- SHA256: `cf237f3c1635f60e987ac90bf056f37618e66ad89eb42f1a56dac4c7b0e37c0f`

## HSC Year 3

The source and spectroscopic lens redshift distributions were extracted
from the publicly accessible tomographic HSC Year 3 data products
released by Zhang et al.

- Paper: https://arxiv.org/abs/2507.01386
- Data repository: https://github.com/ztq1996/hscy3-data-sharing
- Repository commit: `885d5ccaf7444704c4463ce9f2f9c74e9be64048`
- Original file: `3x2pt/hscy3_3x2_b0.fits`
- FITS extensions: `nz_source` and `nz_lens`
- SHA256: `7c542a9ed8871f456e9216689bde8888bab76c703639138a434a080371842c07`

The source distributions were independently cross-validated against
the HSC Year 3 cosmic shear data distributed through the CosmoSIS
Standard Library.

- CosmoSIS Standard Library:
  https://github.com/joezuntz/cosmosis-standard-library
- Repository commit: `a51c641cbd028f6d71629bd4072d2d0f6c6901c7`
- Original file:
  `likelihood/hsc_cosmic_shear/hsc_y3_fourier_shear.sacc`
- SHA256: `a28f9e2e088e92d96d2d87083a6eeeac4c0c84c6b48e033bd3d1dc1bf0d8958f`

All four source redshift grids and distribution arrays were found
to be numerically identical between these two products.

Additional HSC references:

- HSC Year 3 shape catalogue and cosmology data release:
  https://hsc-release.mtk.nao.ac.jp/doc/index.php/s19a-shape-catalog-pdr3/
- Li et al.: https://arxiv.org/abs/2304.00702
- Dalal et al.: https://arxiv.org/abs/2304.00701

## Data processing

Binny preserves the original released redshift coordinates and
distribution values at their original numerical precision.

The accompanying extraction scripts convert the original data into
plain-text tables without smoothing, interpolation, clipping,
or renormalization.

Normalization and parent-distribution reconstruction are performed
separately when constructing tomography.

The HSC Year 3 lens parent distribution is reconstructed using the
released galaxy counts. The source parent distributions are sums
of the released tomographic distributions because the appropriate
population weights are not available in the extracted products.

## Acknowledgements and usage

We gratefully acknowledge the HSC Collaboration, the Subaru Telescope,
the authors of the original cosmological analyses, the SDSS/BOSS
collaborations, and the CosmoSIS developers and maintainers for making
these scientific products and software available.

Users should cite the original scientific publications and acknowledge
the corresponding data releases when using these distributions.

The original data remain subject to their respective upstream terms.
Binny's software license does not supersede those terms or confer
additional rights over third-party data.

Explicit redistribution permission for these particular numerical
products has not been independently established.
