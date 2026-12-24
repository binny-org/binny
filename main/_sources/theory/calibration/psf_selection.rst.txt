.. |logo| image:: ../../_static/assets/logo.png
   :alt: logo
   :width: 32px

|logo| PSF-dependent source selection
=====================================

Binny also implements a workflow for studying how image quality changes
the source populations used in weak lensing analyses.

In realistic surveys, galaxy detection is not the only selection effect.
Even after a galaxy is detected, it may not be sufficiently resolved
relative to the point-spread function (PSF) to provide a reliable shape
measurement. Resolution-based cuts are commonly used in
weak-lensing source catalogs :cite:p:`mandelbaum2018`.

This means that changes in the PSF can modify both the selected source
density and the redshift distribution of galaxies available for
cosmological analyses.

The calibration tools implemented in Binny perform three related tasks:

1. estimate PSF-dependent source selection weights,
2. calibrate how the selected source density changes with PSF size,
3. construct source redshift distributions after depth and PSF selection.

This is exposed through
:func:`binny.calibration.calibrate_psf_depth_from_mock`.

The idea is straightforward. Given a mock catalog containing true
redshifts, apparent magnitudes, intrinsic galaxy sizes, and optionally
galaxy ellipticities, one considers a
sequence of survey depths and PSF values. For each combination, galaxies
are first selected by magnitude and then weighted according to how well
they are resolved relative to the PSF.

The output is therefore not only a set of redshift distributions, but
also a calibration describing how the selected source population changes
as image quality varies.

Selection model
^^^^^^^^^^^^^^^

The calibration combines two forms of source selection.

First, galaxies are selected according to a limiting magnitude,

.. math::

   m \leq m_{\rm lim},

where :math:`m` is the apparent magnitude of a galaxy and
:math:`m_{\rm lim}` is the limiting magnitude of the survey.

Second, the contribution of each selected galaxy is weighted according
to how well it is resolved relative to the PSF.

Galaxy geometry and resolution
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Binny models the intrinsic galaxy as an elliptical Gaussian and the
point-spread function as a circular Gaussian.

Let :math:`a` and :math:`b` denote the intrinsic semi-major and
semi-minor half-light radii of the galaxy, respectively.
The axis ratio and ellipticity are defined as

.. math::

   q = \frac{b}{a},
   \qquad
   e = \frac{a-b}{a+b},
   \qquad
   q = \frac{1-e}{1+e}.

The supported ellipticity convention is :math:`0 \leq e < 1`.
This is the ellipticity magnitude, rather than the alternative
second-moment distortion convention.

For a Gaussian galaxy, the trace of the intrinsic second-moment
matrix is

.. math::

   T_{\rm gal}
   = \frac{a^2+b^2}{2\ln 2}
   = \frac{a^2(1+q^2)}{2\ln 2}.

For a circular Gaussian PSF with half-light radius
:math:`r_{\rm PSF}`, the corresponding trace is

.. math::

   T_{\rm PSF}
   = \frac{2r_{\rm PSF}^2}{2\ln 2}.

Under convolution, the second-moment matrices add, giving

.. math::

   T_{\rm obs} = T_{\rm gal} + T_{\rm PSF}.

Following the second-moment resolution convention
:cite:p:`hirata2003`, the resolution factor is

.. math::

   R
   = 1-\frac{T_{\rm PSF}}{T_{\rm obs}}
   = \frac{T_{\rm gal}}{T_{\rm gal}+T_{\rm PSF}}
   = \frac{a^2(1+q^2)}
          {a^2(1+q^2)+2r_{\rm PSF}^2}.

For circular galaxies, :math:`e=0` and :math:`q=1`, recovering
the original resolution model,

.. math::

   R = \frac{a^2}{a^2+r_{\rm PSF}^2}.

A resolution factor close to one corresponds to a well-resolved
galaxy, while a value close to zero corresponds to a poorly
resolved galaxy.

At fixed intrinsic semi-major half-light radius, increasing
ellipticity reduces the resolution factor because the galaxy
second-moment trace becomes smaller.

This calculation is implemented in
:func:`binny.calibration.resolution_factor`.

The following animation illustrates how a circular Gaussian PSF
changes the apparent shape of an intrinsically elliptical galaxy.
The intrinsic semi-major half-light radius and PSF size are held
fixed while the intrinsic ellipticity varies.

.. image:: ../../_static/animations/psf_ellipticity_sweep.gif
   :alt: Intrinsic and observed galaxy profiles as intrinsic ellipticity varies
   :width: 85%
   :align: center

The observed galaxy becomes broader and rounder than the intrinsic
galaxy. The black contours enclose half of the total flux of each
profile. Independent, fixed colour scales are used to emphasize
the morphological differences between the two profiles.

Size conventions
^^^^^^^^^^^^^^^^

The galaxy-size input ``r_gal`` represents the intrinsic semi-major
half-light radius. The PSF-size input supports two conventions:

- ``psf_size_kind="hlr"``: circular PSF half-light radius (default).
- ``psf_size_kind="fwhm"``: circular PSF full width at half maximum.

For a circular two-dimensional Gaussian with standard deviation
:math:`\sigma`,

.. math::

   r_{\rm HLR} = \sqrt{2\ln 2}\,\sigma,

.. math::

   \mathrm{FWHM} = 2\sqrt{2\ln 2}\,\sigma,

and consequently

.. math::

   r_{\rm HLR} = \frac{\mathrm{FWHM}}{2}.

The conversion is specific to Gaussian profiles and should not be
applied directly to arbitrary PSF profiles, such as Moffat profiles.

Galaxy and PSF sizes must be expressed in consistent angular units.
The resolution factor is dimensionless and invariant under a common
rescaling of both sizes.

Some catalogs report an equivalent-area circularized half-light
radius instead of the semi-major half-light radius. These are related by

.. math::

   r_{\rm circ} = \sqrt{ab} = a\sqrt{q},

.. math::

   a = \frac{r_{\rm circ}}{\sqrt{q}}.

The equivalent-area circularized radius is not necessarily the radius
of a circular aperture containing half of the total galaxy flux.

Binny provides the corresponding conversions through
:mod:`binny.utils.geometry`.

Selection weights
^^^^^^^^^^^^^^^^^

The resolution factor is converted into a source-selection weight
:math:`w(R)` using either a hard threshold,

.. math::

   w_{\rm hard}(R) =
   \begin{cases}
      1, & R \geq R_{\rm min}, \\
      0, & R < R_{\rm min},
   \end{cases}

or a smooth sigmoid transition,

.. math::

   w_{\rm sigmoid}(R)
   = \frac{1}{1+\exp[-(R-R_{\rm min})/\Delta R]},

where :math:`R_{\rm min}` is the minimum resolution threshold and
:math:`\Delta R > 0` controls the transition width.

These selection models are implemented in
:func:`binny.calibration.shear_selection_weight`.

The dependence of the resolution factor and selection weights on
galaxy size is illustrated below for a varying PSF size.

.. image:: ../../_static/animations/psf_resolution_sweep.gif
   :alt: Galaxy resolution and selection weights for varying Gaussian PSF sizes
   :width: 85%
   :align: center

The left panel compares resolution factors for different intrinsic
galaxy ellipticities. The right panel compares hard and sigmoid
selection weights at fixed ellipticity :math:`e=0.4`, using
:math:`R_{\rm min}=0.3` and :math:`\Delta R=0.05`.
The PSF size is displayed in both equivalent Gaussian size conventions.

These weights are then used when estimating source redshift
distributions and selection-weighted source densities from the mock
catalog.

As the PSF increases, the resolution factor generally decreases,
reducing the contribution of small galaxies to the source population.
Because small galaxies are often preferentially found at higher
redshift, this process can modify both the selected source density and
the shape of the resulting redshift distribution.

The following animation illustrates this effect using a synthetic
galaxy population with redshift-dependent apparent sizes.

.. image:: ../../_static/animations/psf_seeing_sweep.gif
   :alt: Changes in the selected source redshift distribution with PSF size
   :width: 85%
   :align: center

The left panel illustrates the relative sizes of a representative
galaxy and the PSF. The right panel shows the normalized redshift
distribution obtained by fitting a Smail model to the
selection-weighted mock catalog. The dashed curve represents the
magnitude-limited parent population before PSF selection.

In this way, the calibration approximates the loss of poorly resolved
galaxies as image quality changes, allowing PSF-dependent source
populations to be propagated into forecasting calculations.

Redshift distribution and number density
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The supplied redshift-bin edges define the support of the calibrated
source population. Galaxies outside this interval, or with invalid
redshifts, magnitudes, or geometry, are excluded.

Let :math:`\mathcal{S}` denote the remaining population satisfying
the magnitude limit. The weighted count in redshift bin :math:`j` is

.. math::

   N_j = \sum_{i \in \mathcal{S}_j} w(R_i),

where :math:`\mathcal{S}_j` is the subset of selected galaxies in
that redshift bin.

The normalized histogram density is

.. math::

   n_j = \frac{N_j}{\Delta z_j \sum_k N_k},

where :math:`\Delta z_j` is the width of bin :math:`j`.

For a population with positive total selection weight, this satisfies

.. math::

   \sum_j n_j \Delta z_j = 1.

This normalization applies to both uniform and nonuniform redshift
bins, including a histogram containing a single bin. If the total
selection weight is zero, the distribution remains zero.

The joint calibration computes the selected source density from
the same population and selection weights,

.. math::

   n_{\rm selected}
   = \frac{1}{A}\sum_{i \in \mathcal{S}} w(R_i)
   = \frac{1}{A}\sum_j N_j.

Here :math:`A` is the survey area in square arcminutes, so the
selected density is expressed in galaxies per square arcminute.

This ensures consistency between the calibrated redshift distribution
and the associated source density.

The standalone function
:func:`binny.calibration.selected_number_density_from_mock`
does not impose a redshift selection.

The smooth redshift distributions shown in the animations are
weighted parametric fits rather than histogram densities.


Why PSF calibration matters
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Weak lensing forecasts depend on the galaxies that can be used for shape
measurements rather than simply the galaxies that can be detected.

As the PSF becomes larger, small galaxies become increasingly difficult
to resolve. In the phenomenological selection model used here, this
usually changes the source sample in two ways:

- the selected source density decreases,
- the redshift distribution can shift as poorly resolved galaxies are
  downweighted or removed.

Because high-redshift galaxies often have smaller apparent sizes, PSF
selection can alter the shape of the parent :math:`n(z)` as well as the
overall source density.

Survey depth and PSF size jointly determine the selected source
population. For a survey area :math:`A`, the selection-weighted
source density is

.. math::

   n_{\rm selected}
   = \frac{1}{A}
     \sum_{i \in \mathcal{S}} w(R_i).

The following animation illustrates the joint dependence on PSF
size and limiting magnitude for a synthetic galaxy population.

.. image:: ../../_static/animations/psf_depth_selection_sweep.gif
   :alt: Joint dependence of redshift distributions and selected source density on PSF size and survey depth
   :width: 85%
   :align: center

The left panel shows fitted, normalized redshift distributions for
three limiting magnitudes. The right panel shows the corresponding
selection-weighted source densities, with markers indicating the
current PSF size.

These illustrative results depend on the assumed mock galaxy
population and should not be interpreted as predictions for a
specific survey. The selected source density is distinct from the
noise-equivalent weak-lensing effective number density
:math:`n_{\rm eff}`.

In the Binny calibration workflow, these effects are summarized by
constructing PSF-dependent source populations directly from mock
catalogs.

This provides a compact description of how image quality propagates into
forecasting inputs without requiring the full mock catalog to be carried
through every later calculation.


What the calibration does not do
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The calibration tools are designed to provide a phenomenological summary
of how source populations change with image quality. They are not
intended to reproduce every aspect of a shear measurement pipeline.

The resolution model assumes elliptical Gaussian galaxies, a circular
Gaussian PSF, and unweighted second moments. It does not model arbitrary
surface-brightness profiles, PSF anisotropy, measurement noise, or
orientation-dependent shear-selection effects.

In particular, the calibration should not be interpreted as a complete
model of shape measurement, PSF correction, or shear estimation.

Rather, it provides a compact approximation to the dominant selection
effects that arise because poorly resolved galaxies are downweighted or
removed from the selected weak lensing source population.

Similarly, the resulting selected source density and redshift distribution
relations are empirical summaries of the mock catalog. They are useful
for forecasting and survey studies, but they do not replace the full
information content of image simulations or end-to-end analyses.

The selected source density should not be confused with the conventional
noise-equivalent weak-lensing effective number density :math:`n_{\rm eff}`.
The Binny calibration describes changes in the selected source population;
it does not model the additional measurement-noise weighting required to
construct :math:`n_{\rm eff}`.

This distinction is important for the theory documentation: Binny
implements a practical interface for modelling changes in source
populations, not a complete weak lensing
measurement framework.


Connection to tomography
------------------------

Once a source population has been calibrated, Binny uses the resulting
redshift distributions as inputs for tomographic analyses.

The PSF calibration itself does not define tomographic bins. Instead, it
determines the parent population available for subsequent tomographic
selection.

It is therefore useful to keep the conceptual separation clear:

- the PSF calibration determines the selected source population,
- the tomography step determines how those galaxies are partitioned into
  bins.

Changes in image quality can therefore affect tomography indirectly by
modifying the parent source population from which the tomographic bins
are constructed.


Summary
-------

Binny implements calibration tools for PSF-dependent source selection
because image quality can alter both the selected source density and
the redshift distribution used in weak lensing forecasts.

Using mock catalogs containing galaxy redshifts, magnitudes, sizes,
and optionally ellipticities,
the calibration constructs source populations across a range of survey
depths and PSF conditions.

This allows image quality effects to be propagated into tomographic
forecasting calculations without requiring the full mock catalog to be
reprocessed for every scenario.

For executable usage examples, see the example pages on PSF-dependent
source selection and calibration from mocks.
