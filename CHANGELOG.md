# Changelog

## Unreleased

### Documentation and animations

- Update tomographic pair animations to use the functional bin selection API.
- Reuse shared PSF geometry utilities in animation scripts.
- Preserve full numerical precision in overlap-based selection visualizations.
- Regenerate the lens-source pair selection animation.
- Resolve linting issues across documentation scripts.
- Centralize scientific references in a shared BibTeX bibliography.
- Add a dedicated references page with author-year citations.
- Expand scientific references and survey data attribution throughout
  the documentation, prioritizing arXiv links where available.
- Clarify mathematical foundations and statistical conventions.
- Link mathematical terminology directly to external resources.
- Connect practical examples to their corresponding theory pages.
- Simplify bibliography author lists and collaboration attribution.
- Remove redundant citations and plotting layout warnings.
- Correct the skew-normal model docstring.
- Audit all scientific theory pages for mathematical correctness and clarity.
- Clarify redshift distribution conventions, tomographic boundaries,
  population normalization, purity, contamination and completeness.
- Consolidate survey preset documentation into the survey overview.
- Simplify all nine survey examples while retaining survey-specific
  modelling assumptions, usage examples and data provenance.
- Extract 30 standalone survey plotting scripts to eliminate duplicated code.
- Restrict the LSST example page to analytical forecast configurations.

### Bin combinations and selection (breaking changes)

- Replace the class-based correlation filtering API with the functional
  `bin_pairs` and `bin_combinations` interfaces in `binny.analysis`.
- Remove the `binny.correlations` subpackage, `BinComboFilter`,
  `make_bin_combo_filter` and associated legacy utilities without
  backward compatibility aliases.
- Support arbitrary-order bin combinations across one or multiple
  tomographic samples.
- Provide explicit Cartesian, diagonal, triangular, off-diagonal
  and nondecreasing topologies.
- Use Cartesian combinations by default without assuming symmetry
  or physical ordering.
- Support mathematical selection expressions involving bin indices,
  redshift statistics, distribution overlaps and user-defined metrics.
- Correct overlap normalization and provide PDF, minimum-area and
  unnormalized overlap conventions.
- Generalize redshift grid alignment across multiple tomographic samples.
- Simplify optional survey analysis metadata for explicit bin selection.
- Expand mathematical documentation, topology illustrations and
  practical selection examples, including higher-order combinations.
- Provide collapsible plotting sources for reproducible visual diagnostics.
- Replace legacy correlation tests with regression tests for the
  functional selection API and overlap mathematics.

## 2.5.0 - 2026-12-24

### Metadata and preset compatibility changes

- Standardize ellipticity dispersion metadata across survey configurations.
- Rename `shape_noise` to `ellipticity_dispersion` and
  `released_shape_noise` to `released_ellipticity_dispersion`.
- Preserve existing numerical values and statistical conventions.
- Replace legacy DESI presets with explicit tracer- and region-specific presets.

### Redshift distribution modelling

- Add cosmology-dependent comoving number-density distributions.
- Extend tabulated redshift distributions with cubic and log-cubic
  interpolation and bounded extrapolation.
- Support piecewise-constant comoving number densities.
- Add generic population-weighted mixtures and cosmology-dependent
  volume-limited redshift distribution models.
- Add `nz_upper_bound` and `nz_grid` for population-based redshift extent and grid construction.
- Support optional redshift tail extension in survey presets while preserving existing cutoffs by default.

### DESI DR1 survey support

- Add all twelve official DESI DR1 v1.5 redshift distributions,
  preserving original filenames and file contents.
- Document data provenance, licensing and SHA-256 checksums.
- Add a public DESI data downloader and command-line interface.
- Add survey area, weighted population and comoving density metadata.
- Add `list_surveys` and `list_survey_presets` for preset discovery.
- Fix binning overrides when switching between explicit and generated boundaries.
- Reorganize survey examples into dedicated survey pages.
- Add DESI redshift and comoving-distance tomography examples.

### DES Y1, Y3 and Y6 survey support

- Add published DES Y1, Y3 and Y6 tomographic effective number densities and ellipticity dispersions, preserving the original FITS metadata and distinguishing cosmology-sample statistics from full-catalogue properties.
- Add six lens and source presets using released DES tomographic redshift distributions.
- Add reproducible data download, extraction and preset generation tools.
- Include published survey footprints, sky fractions, galaxy population statistics,
  selection boundaries, effective number densities and ellipticity dispersion conventions.
- Support population-weighted parent reconstruction from predefined tomography.
- Support custom tomography using reconstructed parent distributions,
  user-supplied population weights or explicit parent models.
- Document data provenance, redistribution status, calibration conventions
  and scientific references.
- Expand DES examples with released and custom tomography comparisons.
- Add regression tests for released distributions, population weighting,
  normalization and custom binning.

### KiDS survey support

- Add five source galaxy presets covering KiDS-450, KiDS+VIKING-450,
  KiDS-1000, KiDS-1000 vdB22 and KiDS-Legacy.
- Include all 25 released tomographic redshift distributions.
- Add reproducible data download, extraction and preset generation tools.
- Include published observational properties, effective number densities,
  ellipticity dispersions and redshift calibration metadata.
- Support parent redshift reconstruction and custom tomographic binning.
- Preserve the original released redshift grids and numerical values.
- Document data provenance, SHA-256 checksums, CC BY 4.0 licensing
  and release-specific acknowledgments.
- Add KiDS tomography examples and regression tests.

### HSC survey support

- Add HSC Y1 and Y3 source galaxy presets and the HSC Y3 SDSS/BOSS
  spectroscopic lens preset.
- Include all 11 released tomographic redshift distributions,
  preserving original redshift grids and numerical values.
- Add reproducible data download, checksum verification, extraction
  and preset generation tools.
- Include published survey footprints, effective number densities,
  galaxy counts, selection boundaries and calibration metadata.
- Include published analysis scale cuts and correlation selections.
- Support population-weighted lens parent reconstruction and custom
  source tomography with user-supplied population weights.
- Cross-validate HSC Y3 source distributions against the CosmoSIS
  Standard Library.
- Document data provenance, redistribution status, SHA-256 checksums
  and scientific references.
- Add redshift and comoving-distance tomography examples and
  regression tests.

### Euclid survey support

- Add Euclid DR1-like and DR3-like simulation benchmark presets
  while retaining the nominal analytical forecast configurations.
- Include six-bin and thirteen-bin photometric redshift distributions,
  preserving original numerical values.
- Support the shared DR3-like photometric lens and source population.
- Add reproducible data download, checksum verification, extraction
  and preset generation tools.
- Include published galaxy number densities, galaxy bias and
  nuisance parameter metadata.
- Support population-weighted parent reconstruction and custom
  tomographic binning.
- Document simulation provenance, CC BY 4.0 licensing, grid
  conventions and scientific references.
- Add Euclid tomography examples and population statistics
  regression tests.

### 4MOST survey support

- Add ten analytical 4MOST Cosmology Redshift Survey (CRS) presets
  covering bright galaxies and luminous red galaxies.
- Include published magnitude-dependent bright galaxy redshift
  distributions and population-weighted parent reconstruction.
- Support spectroscopic and photometric tomography, including
  spectroscopic completeness and effective photo-z uncertainties.
- Include published survey footprints, galaxy number densities,
  galaxy bias and calibration metadata where available.
- Document analytical assumptions, scientific references and
  data provenance.
- Add redshift and comoving-distance tomography examples,
  population statistics and regression tests.

### SPHEREx survey support

- Add eleven SPHEREx forecast presets across the v28, Khek24
  and PowerFull configurations.
- Support five galaxy redshift-precision populations and
  Gaussian observed-redshift assignment.
- Include forecast survey footprints, angular number densities,
  redshift precision ranges and reference cosmology metadata.
- Support native forecast intervals, PowerFull logarithmic
  redshift binning and custom tomographic configurations.
- Document reconstruction assumptions, scientific references,
  data provenance and redistribution status.
- Add tomography examples and population conservation
  regression tests.

### Optional analysis metadata

- Document optional survey and sample analysis metadata, including scale cuts,
  multipole ranges and explicit correlation selection.
- Extend the full photo-z and spec-z configurations and regression tests.

### Fixed

- Correct normalization dependence of weighted quantiles.
- Ensure consistent inclusion of the final bin boundary in deterministic, spectroscopic and zero-scatter photometric binning.

### Documentation and testing

- Extend parent redshift distribution theory and examples to cover
  population mixtures, interpolation and cosmology-dependent models.

- Harmonize the structure and terminology of all survey
  example pages.
- Standardize survey-specific data provenance, licensing and
  acknowledgment documentation.
- Distinguish analytical forecasts, simulation benchmarks and
  observational redshift distributions.
- Standardize compact table styling throughout the documentation.
- Add a comprehensive quick overview of mathematical, numerical
  and scientific conventions.

- Document numerical redshift extents and optional survey grid extension.
- Add analytical, numerical, and backward-compatibility regression tests.
- Document the upstream provenance, catalogue version, checksums, and CC BY 4.0 licensing of the DESI DR1 BGS and LRG SGC distributions.

## 2.4.0 - 2026-12-19

### Breaking changes

- Drop Python 3.10 support and require Python 3.11 or later.
- Normalize mock redshift histograms using their actual bin widths.
- Restrict calibrated populations to the supplied redshift bin support.

### Added

- Support ellipticity-aware Gaussian PSF resolution calculations.
- Support Gaussian PSF half-light radius (HLR) and full width at half maximum (FWHM) conventions.
- Add galaxy geometry utilities for ellipticity, axis ratio, and angular size conversions.
- Support conversions between semi-major-axis and equivalent-area circularized half-light radii.
- Propagate object-level galaxy ellipticity throughout PSF selection and calibration.
- Record the PSF size convention in calibration metadata.
- Extend Python compatibility testing through Python 3.14.

### Changed

- Preserve the circular-galaxy approximation as the default PSF selection model.
- Retain HLR as the default PSF size convention.
- Improve numerical stability of resolution factors and sigmoid selection weights.
- Strengthen validation of galaxy geometry, PSF sizes, calibration grids, redshift bin edges, and survey areas.
- Synchronize the dependency lockfile with the updated Python requirements.

### Fixed

- Correct PSF resolution calculations for elliptical Gaussian galaxies.
- Correct redshift histogram normalization for nonuniform and single-bin grids.
- Ensure jointly calibrated redshift distributions and selected number densities describe the same galaxy population.
- Preserve object-level ellipticity alignment during catalogue selection.
- Handle invalid catalogue entries and zero-weight populations consistently.
- Eliminate redundant selection-weight calculations during joint calibration.

### Documentation and testing

- Expand the theoretical documentation of Gaussian PSF convolution, galaxy geometry, resolution factors, and population selection.
- Document angular size conventions, normalization, and model assumptions.
- Clarify the distinction between selection-weighted source density and noise-equivalent effective number density.
- Extend the PSF calibration examples and geometry API reference.
- Add four scientific animations illustrating PSF seeing, galaxy resolution, ellipticity, and magnitude-dependent selection.
- Add analytical, numerical stability, validation, and regression tests.
- Independently validate Gaussian convolution through numerical second-moment calculations.
- Validate 96 calibration configurations across selection models, size conventions, and normalization modes.
- Pass 2505 unit tests and 17 documentation tests.

## 2.3.1 - 2026-12-06

### Added

- Expose the installed package version through `binny.__version__`.

### Fixed

- Synchronize the dependency lockfile with the package version.

### Testing

- Update public API regression tests to include the version attribute.

## 2.3.0 - 2026-12-06

### Added

- Add `photoz_probability_density` for evaluating continuous conditional photometric-redshift densities with Gaussian core and outlier components.
- Add `specz_probability_density` for evaluating continuous conditional spectroscopic-redshift densities with constant or redshift-dependent measurement scatter.
- Support NumPy broadcasting across true and observed redshift grids.
- Expose both probability density functions through the public `binny.binning` namespace.

### Documentation and testing

- Expand the theoretical documentation of conditional redshift probability densities.
- Clarify the distinction between continuous measurement densities and discrete tomographic response models.
- Document normalization conventions and the zero-scatter Dirac delta limit.
- Add conditional density visualization examples for photometric and spectroscopic redshifts.
- Add analytical, normalization, broadcasting, and parameter validation tests.
- Verify numerical consistency with existing photometric assignment probabilities and spectroscopic response matrices.
- Preserve existing tomography and response-matrix calculations.

## 2.2.0 - 2026-12-04

### Breaking changes

- Replace `normalize_frac` with explicit `fraction_mode` conventions (`parent` and `selected`).
- Replace ambiguous galaxy density and count helpers with explicit angular and comoving interfaces.
- Separate angular and comoving number-density outputs in population statistics.
- Remove redundant density and count fields from tomography metadata.
- Require an explicit population convention for angular number densities when none is specified in the survey configuration.

### Added

- Add `survey_population_stats` for resolving population statistics directly from tomography results.
- Support constant, bin-dependent, and tabulated comoving number densities.
- Support volume-weighted aggregation of tabulated DESI populations across aligned redshift bins.
- Add validation of tabulated counts, volumes, densities, and bin boundaries.
- Specify the parent population convention for the LSST DP2 catalogue.

### Fixed

- Correct the Euclid spectroscopic redshift scatter parametrization.
- Preserve constant comoving number densities independently of population fractions.
- Support incomplete and overlapping populations without enforcing unit-sum parent fractions.
- Preserve full numerical precision in population statistics by default.

### Documentation and testing

- Expand the theoretical documentation of population fractions and number-density conventions.
- Add survey population statistics examples for LSST, DESI, and Euclid.
- Expand unit, integration, and numerical consistency tests.
- Validate downstream integration with DSF.

## 2.1.0 - 2026-12-04

### Breaking changes

- Removed support for legacy class-based LFKit interfaces.
- Removed the redundant `lf` and `lf-cosmo` optional dependency groups.

### Changed

- Updated luminosity-function integration to use the functional LFKit v1.1.0 API.
- Made LFKit a core runtime dependency.
- Simplified luminosity-function integration, documentation, and examples.

### Testing and validation

- Added numerical regression tests for static and evolving LFKit models.
- Verified numerical equivalence of the GAMA luminosity-function evolution models.

## 2.0.0 - 2026-11-19

### Breaking changes

- Reorganized the public API into seven primary namespaces: `nz`, `binning`, `tomography`, `calibration`, `analysis`, `surveys`, and `style`.
- Unified deterministic, photometric, spectroscopic, and custom selection-based tomography construction through `build_tomography()`.
- Removed redundant construction functions, obsolete aliases, and previous module paths.
- Standardized normalization arguments across tomography construction interfaces.
- Introduced a consistent nested metadata structure.
- Removed backward compatibility with superseded public interfaces.

### Added

- Dedicated `binny.calibration`, `binny.analysis`, and `binny.style` namespaces.
- Unified probability-based and weight-based selection functionality.
- Consistent metadata and photo-z assignment diagnostics across construction workflows.
- Improved serialization of large and multidimensional metadata arrays.
- Public API validation and comprehensive regression tests.
- Dedicated package architecture documentation.

### Changed

- Consolidated tomography construction from direct arrays, binning specifications, and survey configurations into a shared functional pipeline.
- Separated bin-edge resolution, redshift assignment, distribution construction, and metadata generation.
- Relocated calibration, distribution analysis, and plotting utilities into dedicated namespaces.
- Centralized normalization, integration, validation, and distribution-comparison utilities.
- Standardized parent distribution and tomographic bin normalization conventions.
- Preserved pre-normalization bin integrals for population fraction calculations.
- Simplified plotting palettes and colormap interfaces.
- Moved `cmasher` from runtime dependencies to documentation dependencies.
- Migrated survey presets, benchmarks, examples, and documentation to the reorganized API.
- Extensively expanded and reorganized theoretical documentation.

### Numerical improvements

- Replaced grid-dependent spectroscopic measurement-scatter averaging with continuous integration over true-redshift bin intervals.
- Made spectroscopic Gaussian response matrices independent of redshift grid resolution and spacing.
- Improved numerical integration of narrow Gaussian measurement-scatter distributions.
- Ensured consistent quadrature conventions throughout tomography construction and metadata generation.
- Improved validation of bin edges, selection probabilities, selection weights, and normalization inputs.

### Fixed

- Inconsistent normalization and integration behavior across tomography construction methods.
- Inconsistent parent distribution handling and population fraction calculations.
- Numerical sensitivity of spectroscopic scatter calculations to redshift grid sampling.
- Inconsistent metadata structures and serialization of NumPy arrays.
- Outdated spectroscopic scatter model identifiers in packaged survey configurations.
- Duplicate implementations and redundant public entry points.

### Migration

This release is not backward-compatible with previous `1.x` releases.

Use the following primary namespaces:

- `binny.nz` for parent redshift distributions, distribution models, and mock catalog sampling.
- `binny.binning` for binning schemes, bin edges, and redshift assignment models.
- `binny.tomography` for tomographic distribution construction and externally supplied bins.
- `binny.calibration` for redshift distribution calibration, photo-z error fitting, and PSF-dependent selection.
- `binny.analysis` for distribution statistics, comparisons, sample composition, and bin combination filtering.
- `binny.surveys` for survey configurations and presets.
- `binny.style` for plotting palettes, colormaps, and visualization utilities.

Use `build_tomography()` with the appropriate assignment method instead of the removed specialized photo-z and spec-z builders.

Use `normalize_input` and `normalize_bins` to control parent and individual bin normalization independently where supported.

Existing workflows that access tomography metadata must be updated to use the new nested metadata structure.

### Testing and validation

- Expanded unit, regression, invariance, and public API tests.
- More than 28,000 passing tests, including the full slow-test suite.
- Branch-aware test coverage exceeding 95%.
- Passing documentation tests, documentation builds, and Ruff checks.

## 1.3.0 - 2026-11-13

### Added

- Mock redshift catalog sampling from tabulated parent distributions using exact inverse-CDF sampling.
- Support for nonuniform redshift grids, reproducible sampling, optional catalog weights, and user-defined observation models.
- Unit tests, theoretical documentation, and executable examples.

## 1.2.0 - 2026-11-12

### Changed

- Automated PyPI publishing and GitHub release creation through GitHub Actions.
- Updated Ruff and pre-commit configuration.
- Reformatted benchmark and documentation scripts.
- Updated release metadata and Sphinx configuration.

## *1.1.0 - 2026-11-12*

### *Added*

- Generalized \(\alpha\)–\(\beta\) tomographic binning schemes.
- Flexible coordinate grids and sampling strategies.
- Support for explicit bin edges, custom bin ranges, and mixed binning schemes.
- Unified binning specifications and scheme registry.
- Support for generalized binning in survey YAML configurations.
- New theoretical documentation, examples, and visualizations.

### *Changed*

- Unified bin-edge resolution across photo-z and spec-z tomography.
- Refactored mixed-segment binning and coordinate handling.
- Extended the public API with `build_tomography_from_spec` and additional binning utilities.
- Expanded tests and updated documentation for the generalized binning framework.

### *Compatibility*

- Updated binning interfaces and configuration conventions; existing code using previous interfaces may require migration.

## 1.0.0 - 2026-11-10

### Breaking changes

- Replaced the legacy stateful tomography API with a functional API.
- Removed the `NZTomography` and `TomographyBins` classes.
- Removed backward compatibility with the previous tomography interfaces.
- Updated tomography construction, binning, composition, diagnostics, and survey workflows to use the new API.

### Added

- Introduced the `Tomography` data container and `build_tomography()` function.
- Added `build_survey_tomography()` for constructing tomography from survey presets.
- Added `build_predefined_tomography()` and `load_predefined_bins()` for externally supplied tomographic distributions.
- Added support for custom assignment functions in the generic binning engine.
- Added reusable bin construction with shared normalization, validation, and metadata handling.
- Added functional utilities for combining, comparing, and analyzing tomographic distributions.
- Added photo-z core-and-tail error fitting utilities.
- Added support for combining parent redshift distributions defined on different grids through interpolation.

### Changed

- Reorganized the package into dedicated modules for axes, binning, tomography, redshift-distribution modelling, surveys, and correlations.
- Consolidated common binning, normalization, and validation functionality.
- Simplified tomography construction and reduced reliance on mutable internal state.
- Updated tests, examples, and documentation to reflect the functional API.

### Migration

The previous `NZTomography` and `TomographyBins` interfaces are no longer supported.

Use the following entry points instead:

- `build_tomography()` for general tomography construction.
- `build_survey_tomography()` for survey-based tomography.
- `build_predefined_tomography()` for externally supplied bins.
- `Tomography` for accessing the resulting distributions and metadata.

This release is not backward-compatible with previous `0.x` releases.

## 0.6.1

### Fixed

- `binny.cosmology.ccl_wrappers` checks at import time if CCL is installed.
- Functions dependent on CCL will tell the user to install CCL if it is not available.
