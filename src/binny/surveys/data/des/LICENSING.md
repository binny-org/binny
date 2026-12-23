# DES data licensing and redistribution

The DES redshift distributions originate from publicly released
cosmology data products of the Dark Energy Survey Collaboration.

The Y1 and Y3 products are obtained directly from the DES public data
server. The Y6 product is obtained from a pinned revision of the
CosmoSIS standard library, following its public DES Y6 data release.

Binny extracts only the numerical tomographic redshift distributions
and associated provenance metadata. Original FITS products, galaxy
catalogues, covariance matrices and measured correlation functions
are not included in the extracted dataset.

The extraction procedure is reproducible using the accompanying
download and extraction utilities. Original source locations and
SHA-256 checksums are recorded in the data provenance metadata.

## Redistribution status

The source products are publicly accessible. However, explicit
redistribution terms for the extracted DES numerical tables have
not yet been independently verified.

No additional license is asserted over the original DES data.
Binny's MIT software license does not establish licensing terms
for third-party scientific data.

Public redistribution of the extracted tables remains subject to
confirmation of the applicable DES data-use conditions.

## Attribution and references

- DES data access: https://www.darkenergysurvey.org/the-des-project/data-access/
- DES acknowledgments: https://des.ncsa.illinois.edu/thanks
- DES Y6 data release: https://github.com/cosmosis-developers/cosmosis-standard-library/pull/248

See ACKNOWLEDGMENTS.md for the full DES acknowledgment and
CosmoSIS attribution.
