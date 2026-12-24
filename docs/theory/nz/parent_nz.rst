.. |logo| image:: ../../_static/assets/logo.png
   :alt: logo
   :width: 32px

|logo| Analytic parent n(z) models
==================================

Why model a parent :math:`n(z)`?
--------------------------------

In many forecasting or methodology studies, the starting point is not
a fully observed galaxy catalog but an analytic or semi-analytic description
of the source population. A parent distribution :math:`n(z)` is useful because
it provides a compact way to encode the overall redshift structure of the sample
before introducing tomographic cuts, photo-:math:`z` uncertainties,
or survey-specific selection effects.

This has several advantages:

- it provides a smooth, controllable baseline population,
- it makes synthetic or survey-inspired tests reproducible,
- it allows one to vary depth or shape parameters in a simple way,
- and it separates the description of the overall galaxy population from
  the later step of constructing tomographic bins.

Conceptually, Binny treats the parent :math:`n(z)` as the continuous
distribution from which the tomographic bin curves are derived. The bin
curves therefore inherit many of their qualitative properties from the
choice of parent model.

What is implemented in Binny
----------------------------

Binny provides a registry of named parent redshift-distribution models.
At present, the following models are implemented:

- ``smail``
- ``shifted_smail``
- ``gaussian``
- ``gaussian_mixture``
- ``gamma``
- ``schechter``
- ``lognormal``
- ``skew_normal``
- ``student_t``
- ``tophat``
- ``mixture``
- ``tabulated``
- ``volume_limited``
- ``comoving_density``
- ``luminosity_function``

These models are exposed through the parent-distribution registry and
can be evaluated through :func:`binny.nz.nz_model`.

The purpose of the registry is not to claim that all of these models are
equally realistic for survey forecasting. Rather, Binny supports a small
family of parent distributions because different use cases benefit from
different levels of realism, simplicity, or flexibility. Some models are
well suited to survey-like baseline populations, while others are useful
as controlled toy models for testing, pedagogy, or stress tests of a
binning workflow.

Survey-like baseline models
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Among the implemented models, the **Smail distribution** :cite:p:`smail1994` is the most
natural default for many survey-like applications. It is widely used in
forecasting because it provides a smooth, unimodal distribution with a
rising low-redshift part and a decaying high-redshift tail. This makes
it a convenient phenomenological description of a magnitude-limited
galaxy sample.

In Binny, the Smail-like parent distribution is parameterized through a
redshift scale :math:`z_0` and two shape parameters, usually written as
:math:`\alpha` and :math:`\beta`. In schematic form,

.. math::

   n(z) \propto \left(\frac{z}{z_0}\right)^{\alpha}
   \exp\!\left[-\left(\frac{z}{z_0}\right)^{\beta}\right].

Mathematically, this is a `generalized gamma shape <https://en.wikipedia.org/wiki/Generalized_gamma_distribution>`_.
For the conventional Smail family with :math:`\beta>0`, integrability
over the full positive redshift domain requires :math:`z_0>0` and
:math:`\alpha>-1`.
The `gamma <https://en.wikipedia.org/wiki/Gamma_distribution>`_ and `Weibull distributions <https://en.wikipedia.org/wiki/Weibull_distribution>`_
are special cases of this family.

The role of these parameters is intuitive:

- :math:`z_0` sets the characteristic redshift scale,
- :math:`\alpha` controls how rapidly the distribution rises at low redshift,
- :math:`\beta` controls how quickly the high-redshift tail falls off.

This functional form is especially useful because it is simple enough to
work with analytically and numerically, while still being flexible
enough to mimic the broad shape of galaxy samples encountered in many
forecasting studies.

The typical values of the shape parameters are not arbitrary. In many
forecasting applications one often encounters values around

.. math::

   \alpha \approx 2, \qquad \beta \sim 1\text{–}1.5.

This choice reflects two broad features of magnitude-limited galaxy
samples.

At low redshift, the number of galaxies in a thin redshift shell scales
approximately with the comoving volume element,

.. math::

   \mathrm{d}V \propto z^2\, \mathrm{d}z,

which is the leading-order behavior of the cosmological volume element
for small redshift. If the comoving galaxy number density and selection completeness
are approximately constant over this range, the redshift distribution
rises approximately as :math:`n(z) \propto z^2`.

At higher redshift, the distribution must eventually decline. This turnover is
primarily driven by survey selection effects. As distance increases,
galaxies appear fainter and a magnitude-limited survey progressively loses
objects beyond a characteristic depth set by the survey flux limit and the
galaxy luminosity function. The exponential factor in
the Smail model mimics this suppression, with the parameter
:math:`\beta` controlling how sharply the high-redshift tail falls.

Values of :math:`\beta` around unity therefore produce a gradual
survey-like decline, while larger values lead to a steeper cutoff.

The parameter :math:`z_0` sets the characteristic redshift scale at
which the distribution transitions from the low-redshift power-law rise
to the high-redshift exponential suppression. For positive
:math:`\alpha` and :math:`\beta`, the peak occurs at

.. math::

   z_{\rm peak} = z_0 \left(\frac{\alpha}{\beta}\right)^{1/\beta},

so :math:`z_0` should be interpreted as a scale parameter rather than
the peak location itself.

.. image:: ../../_static/animations/smail_parameter_sweep.gif
   :alt: Animated Smail parameter sweep
   :width: 100%
   :align: center

In practice these parameters are rarely interpreted as physical
constants. Instead, they serve as convenient phenomenological controls
that allow the analytic distribution to reproduce the broad statistical
shape of a magnitude-limited galaxy population.

For this reason, the Smail model is often a natural first choice when one wants
a survey-like parent :math:`n(z)` without committing to a more complicated
catalog-level model.

That said, it should be viewed as a **practical baseline model**, not as
a universally correct description of every galaxy sample. Real survey
populations can contain asymmetries, shoulders, broader tails, or
multi-component structure that are not always captured by a single Smail
profile.

Other useful parent models
^^^^^^^^^^^^^^^^^^^^^^^^^^

Although Smail is a natural baseline, the other implemented models serve
important purposes.

**Shifted Smail**
   This is a variation of the standard Smail profile in which the
   distribution is displaced in redshift by a fixed offset.
   It is useful when the population effectively begins above some
   nonzero redshift, or when one wants a survey-like shape with a
   delayed onset.

`Gaussian <https://en.wikipedia.org/wiki/Normal_distribution>`_
   A simple single-peaked toy model. It is not usually intended as a
   realistic description of a magnitude-limited galaxy sample, but it is
   extremely useful for controlled tests because its width and center are
   easy to interpret.

`Gaussian mixture <https://en.wikipedia.org/wiki/Mixture_distribution>`_
   A flexible extension that allows more than one component. This is
   useful for studying multimodality, secondary structure, or
   population mixtures that a single-peaked model cannot represent.
   In Binny, the Gaussian mixture weights multiply unnormalized
   Gaussian components and therefore represent relative amplitudes,
   not integrated population fractions. Use the population-weighted
   ``mixture`` model when the weights should represent fractions.

**Gamma**
   A positive-support distribution with a survey-like asymmetry. It can
   resemble a smooth galaxy population while offering a slightly
   different parameterization from Smail. It is equivalent to
   a Smail shape with :math:`\beta=1`, :math:`\alpha=k-1`
   and :math:`z_0=\theta`, up to an overall amplitude.

**Schechter-like**
   A phenomenological form inspired by shapes that combine a low-redshift
   rise with an exponential suppression. It can be useful when one wants
   a smooth asymmetric profile with a simple exponential cutoff. The implemented shape is exactly the
   Smail model with :math:`\beta=1`. Its name reflects the
   functional form of the Schechter luminosity function
   :cite:p:`schechter1976`, rather than a direct luminosity-function
   calculation.

`Lognormal <https://en.wikipedia.org/wiki/Log-normal_distribution>`_
   Useful for positively supported, skewed distributions. It can provide
   broader asymmetric shapes and is sometimes a convenient alternative
   when one wants stronger skewness.

`Skew-normal <https://en.wikipedia.org/wiki/Skew_normal_distribution>`_
   A generalization of the Gaussian that introduces asymmetry in a more
   direct way. It is useful when a single peak is still appropriate but
   symmetric Gaussian behavior is too restrictive.

`Student-t <https://en.wikipedia.org/wiki/Student%27s_t-distribution>`_
   Useful when one wants heavier tails than a Gaussian. This can be
   helpful for stress tests in which broad wings or outlying structure
   are intentionally emphasized. Its scale parameter is not
   generally equal to the standard deviation.

`Top-hat <https://en.wikipedia.org/wiki/Continuous_uniform_distribution>`_
   A compact-support toy model that is nonzero only over a finite
   interval. This is not intended as a realistic survey population, but
   it is very useful for debugging, pedagogy, and clean demonstrations
   of how binning and overlap behave in idealized settings.

Taken together, these models allow Binny to cover three broad use cases:

- survey-like baseline populations,
- flexible alternatives with skewness or multiple components,
- and deliberately simple toy models for controlled tests.

Population-weighted mixtures
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The ``mixture`` model combines registered redshift distributions
using relative population weights, following the usual
probability-mixture construction:

.. math::

   n(z)=\sum_i \frac{w_i}{\sum_j w_j}
   \frac{n_i(z)}{\int n_i(z')\,\mathrm{d}z'}.

Each component is normalized independently. The resulting mixture
is always normalized to unit integral on the supplied grid.

Tabulated distributions
^^^^^^^^^^^^^^^^^^^^^^^

The ``tabulated`` model supports `linear <https://en.wikipedia.org/wiki/Linear_interpolation>`_,
`cubic spline <https://en.wikipedia.org/wiki/Spline_interpolation>`_ and log-cubic interpolation.
Log-cubic interpolation requires strictly positive input values.

Outside the native support, the distribution is zero by default.
Linear extrapolation requires an explicit finite ``z_range`` and
uses endpoint slopes in the interpolation space.

Cosmology-dependent distributions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A comoving number density is converted to an angular redshift
distribution through the cosmological comoving volume element
:cite:p:`hogg1999`,

.. math::

   \frac{\mathrm{d}N}{\mathrm{d}z\,\mathrm{d}\Omega}
   =
   \bar{n}_{\mathrm{com}}(z)
   \frac{c D_M^2(z)}{H(z)}.

The ``volume_limited`` model assumes constant comoving density
within a finite redshift interval.

The ``comoving_density`` model accepts redshift-dependent
densities in :math:`\mathrm{Mpc}^{-3}`, supporting step, linear,
cubic and log-cubic interpolation.

Both models accept a cosmology object, cosmological parameters
or a custom volume-weight function.

Choosing a model in practice
----------------------------

The choice of parent :math:`n(z)` should reflect the goal of the
calculation.

If the goal is a simple survey-motivated forecast, the Smail model is
usually the most appropriate default. It is smooth, interpretable, and
widely used as a compact description of magnitude-limited galaxy
samples.

If the goal is to study more complicated parent-population structure,
models such as ``gaussian_mixture``, ``skew_normal``, or ``lognormal``
can be useful because they introduce asymmetry or multiple components in
a controlled way.

If the goal is to test the mechanics of a tomographic pipeline rather
than emulate a realistic survey population, simpler toy models such as
``gaussian`` or ``tophat`` are often preferable because they make the
effect of each modeling choice easier to isolate and interpret.

In other words, the “best” model is not universal: it depends on whether
one is prioritizing realism, flexibility, or controlled simplicity.

Normalization and interpretation
--------------------------------

In Binny, parent distributions are typically evaluated on a supplied
redshift grid and may optionally be normalized on that grid.

When ``normalize=True`` is used, the returned parent distribution is
scaled so that its integral over the provided redshift grid is unity:

.. math::

   \int n(z)\,\mathrm{d}z = 1.

In that case, :math:`n(z)` should be interpreted as a **normalized
redshift probability density** rather than an absolute number count.

This distinction matters. A normalized parent :math:`n(z)` describes the
**shape** of the galaxy population in redshift, while its overall
surface density must be supplied separately. The effective number
density may differ from the raw galaxy surface density.

This separation is deliberate and useful. It allows Binny to treat the
redshift structure of the sample independently from the survey surface
density, which is especially convenient in forecasting workflows.

Numerical redshift extent
-------------------------

For distributions with extended tails, the upper numerical redshift
bound can be chosen such that

.. math::

   \frac{\int_{z_{\max}}^\infty n(z)\,\mathrm{d}z}
        {\int_0^\infty n(z)\,\mathrm{d}z}
   \leq \epsilon,

where :math:`\epsilon` is the tolerated omitted population fraction.
Binny provides :func:`binny.nz.nz_upper_bound` and
:func:`binny.nz.nz_grid` for this purpose.
Compact and tabulated distributions retain their upper support bounds.
For luminosity-function models, the omitted fraction is estimated
numerically within a finite reference domain rather than over the
entire positive redshift range.

This criterion controls population completeness rather than the
numerical convergence of derived cosmological observables.
