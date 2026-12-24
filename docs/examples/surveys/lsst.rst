LSST survey
===========

Binny provides analytical LSST forecast configurations for lens
and source galaxy samples in Year 1 and Year 10.

The analytical configurations are based on the DESC Science
Requirements Document :cite:p:`desc_srd` and are intended for
forecasting rather than representing calibrated observational
redshift distributions.

Available presets
-----------------

.. list-table:: Available LSST galaxy samples
   :header-rows: 1
   :class: binny-table compact-table

   * - Configuration
     - Role
     - Origin
   * - Year 1
     - Lens and source
     - Analytical forecast
   * - Year 10
     - Lens and source
     - Analytical forecast

.. dropdown:: Show LSST YAML preset
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../../src/binny/surveys/configs/lsst_survey_specs.yaml
      :language: yaml
      :caption: LSST survey configuration


Loading a preset
----------------

The analytical presets are selected using the survey year and role.

.. code-block:: python

   from binny.surveys import build_survey_tomography

   source = build_survey_tomography(
       "lsst",
       year="1",
       role="source",
   )

Tomographic redshift distributions
----------------------------------

The figure below loads the LSST preset directly through Binny, constructs
the corresponding tomographic bins, and plots the resulting redshift
distributions for lens and source samples in years 1 and 10.

.. plot:: scripts/survey_examples/lsst/tomographic_distributions.py
   :include-source: False
   :width: 900

.. dropdown:: Show LSST plotting code
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../scripts/survey_examples/lsst/tomographic_distributions.py
      :language: python


Population statistics
---------------------

Analytical forecast populations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Angular number densities can be allocated using either the parent
population or selected population convention.

In this example, the supplied LSST source density is interpreted as
the total density of the selected population.

.. code-block:: python

   from binny.surveys import (
       build_survey_tomography,
       survey_population_stats,
   )

   source = build_survey_tomography(
       "lsst",
       role="source",
       year="1",
       include_tomo_metadata=True,
   )

   population = survey_population_stats(
       source,
       fraction_mode="selected",
   )

   print(population["fractions"])
   print(population["angular_density_per_bin"])


To preserve population contributions relative to the parent
distribution instead:

.. code-block:: python

   population = survey_population_stats(
       source,
       fraction_mode="parent",
   )

   print(population["angular_density_per_bin"])


The appropriate convention depends on the population represented by
the supplied number density.
