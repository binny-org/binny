Roman survey
============

Binny provides analytical Roman forecast configurations based on
the High Latitude Survey (HLS) and wide survey scenarios
of :cite:t:`wenzl2022`.

These configurations describe photometric lens and source
populations for forecasting rather than calibrated observational
redshift distributions.

The source ellipticity dispersion follows the two-component
convention of the original forecast configuration, with
:math:`\sigma_e = 0.37`. This differs from the per-component
convention used in some newer Roman forecasts
:cite:p:`eifler2024`, with :math:`\sigma_e = 0.26`.

Available presets
-----------------

.. list-table:: Available Roman galaxy samples
   :header-rows: 1
   :class: binny-table compact-table

   * - Scenario
     - Role
     - Origin
   * - ``hls_optimistic``
     - Lens and source
     - Analytical forecast
   * - ``hls_conservative``
     - Lens and source
     - Analytical forecast
   * - ``wide``
     - Lens and source
     - Analytical forecast

.. dropdown:: Show Roman YAML preset
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../../src/binny/surveys/configs/roman_survey_specs.yaml
      :language: yaml
      :caption: Roman survey configuration


Loading a preset
----------------

The Roman forecast configurations are selected using the scenario
and galaxy sample role.

.. code-block:: python

   from binny.surveys import build_survey_tomography

   source = build_survey_tomography(
       "roman",
       scenario="hls_optimistic",
       role="source",
   )

The same interface supports ``hls_conservative`` and ``wide``,
with either ``role="lens"`` or ``role="source"``.

Tomographic redshift distributions
----------------------------------

The figure below loads the Roman preset directly through Binny and
visualizes the resulting photometric lens and source tomographic bins.
The top row compares the optimistic High Latitude Survey (HLS)
configuration against the conservative HLS configuration, while the
bottom row shows the wide survey configuration.

.. plot:: scripts/survey_examples/roman/tomographic_distributions.py
   :include-source: False
   :width: 900

.. dropdown:: Show Roman plotting code
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../scripts/survey_examples/roman/tomographic_distributions.py
      :language: python
