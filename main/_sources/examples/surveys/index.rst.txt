Surveys
=======

Examples for working with survey configurations, redshift
distributions, tomography and survey population statistics.

Survey presets
--------------

Binny provides built-in YAML survey configurations containing parent
redshift distributions, tomography specifications, uncertainty models,
and optional observational metadata.

Discover available surveys and their presets:

.. code-block:: python

   from pprint import pprint
   from binny.surveys import list_surveys, list_survey_presets

   print(list_surveys())
   pprint(list_survey_presets("desi"))

To inspect all available presets:

.. code-block:: python

   for survey in list_surveys():
       pprint(list_survey_presets(survey))

Preset descriptions include sample identifiers, roles, survey years,
scenarios, names, and redshift types, where specified.

Load or inspect a complete survey configuration:

.. code-block:: python

   from binny.surveys import (
       list_survey_configs,
       load_survey_config,
       show_survey_config,
   )

   print(list_survey_configs())
   cfg = load_survey_config("lsst")
   show_survey_config("lsst")

Construct tomography from a built-in preset:

.. code-block:: python

   from binny.surveys import build_survey_tomography

   source = build_survey_tomography(
       survey="lsst",
       role="source",
       year="1",
   )

A loaded configuration can also be passed directly to the builder.
Discovery functions read the packaged YAML files and automatically
include new surveys and presets.

Presets retain their configured redshift cutoff by default.
Set ``tail_tolerance=1e-4`` in ``build_survey_tomography`` or
``z_grid.tail_tolerance`` in YAML to extend the numerical grid while
preserving its original points, resolution, and binning interval.
Explicit redshift grids and predefined tomography are unaffected.


Survey examples
---------------

.. toctree::
   :maxdepth: 1

   4most
   des
   desi
   euclid
   hsc
   kids
   lsst
   roman
   spherex


Survey population statistics
----------------------------

Survey configurations may include angular and comoving number
densities, survey footprints, and other sample properties.

Use :func:`binny.surveys.survey_population_stats` with a tomography
constructed using ``include_tomo_metadata=True``. Available quantities
depend on the configuration; see the individual survey examples.


Optional analysis metadata
--------------------------

Survey configurations may contain optional descriptive metadata
for downstream cosmological analyses.

Survey-wide analysis choices can be recorded under
``survey_meta.analysis``. Choices specific to an individual galaxy
sample can be recorded under ``sample_properties.analysis``.

Each named analysis may contain arbitrary user-defined fields.

Recommended fields include:

.. list-table:: Optional analysis metadata
   :header-rows: 1
   :class: binny-table compact-table

   * - Field
     - Description
   * - ``observables``
     - Observables or cosmological probes included in the analysis.
   * - ``multipole_ranges``
     - Multipole limits, optionally specified per observable.
   * - ``angular_scale_cuts``
     - Angular scale limits with explicit angular units.
   * - ``physical_scale_cuts``
     - Physical scale limits with explicit distance units.
   * - ``excluded_bins``
     - Analysis-specific tomographic bin exclusions.
   * - ``bin_numbering``
     - Convention used to identify tomographic bins.
   * - ``reference``
     - Scientific references and provenance for the analysis choices.

These fields are optional conventions rather than a restrictive
schema. Users may supply additional fields as required.

For example:

.. code-block:: yaml

   survey_meta:
     analysis:
       example:
         observables:
           - cosmic_shear
         multipole_ranges:
           cosmic_shear:
             min: 20
             max: 2000
         angular_scale_cuts:
           cosmic_shear:
             unit: arcmin
             min: 5.0
             max: 250.0

The numerical values above are illustrative and do not represent
recommended cuts for a particular survey.

Survey-wide metadata can be retrieved from the tomography object:

.. code-block:: python

   from binny.surveys import build_survey_tomography

   result = build_survey_tomography(
       "des",
       year="y6",
       role="source",
       include_survey_metadata=True,
   )

   analysis = result.survey_metadata["survey_meta"].get("analysis", {})

Sample-specific analysis metadata can be supplied through overrides:

.. code-block:: python

   result = build_survey_tomography(
       "des",
       year="y6",
       role="source",
       overrides={
           "sample_properties": {
               "analysis": {
                   "custom": {
                       "bin_numbering": "zero_based",
                       "excluded_bins": [1],
                   },
               },
           },
       },
   )

   analysis = result.spec["sample_properties"]["analysis"]

Binny preserves this metadata without applying the specified analysis
cuts, removing bins, or restricting correlation combinations.

Downstream software is responsible for interpreting these quantities.
Binny separately provides correlation-combination construction,
redshift-overlap diagnostics, and configurable bin-combination
filters through ``binny.analysis``.


Using analysis metadata for correlation selection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Survey configurations may optionally store analysis-specific
choices alongside the tomographic configuration.

These quantities remain descriptive metadata until explicitly
used by the user. Binny does not automatically remove bins
or restrict their combinations.

The optional ``correlation_selection`` mapping can contain
arguments accepted by :func:`binny.analysis.bin_pairs`.

For example:

.. code-block:: yaml

   sample_properties:
     analysis:
       example:
         bin_numbering: zero_based
         excluded_bins: [1]
         correlation_selection:
           topology: upper

The configuration can then be used to construct the desired
combinations explicitly:

.. code-block:: python

   from binny.analysis import bin_pairs
   from binny.surveys import build_survey_tomography

   result = build_survey_tomography(
       config_file="example_full_photoz.yaml",
       year="1",
       role="source",
   )

   analysis = result.spec["sample_properties"]["analysis"]["example"]

   included = set(analysis.get("included_bins", result.bins))
   excluded = set(analysis.get("excluded_bins", []))
   allowed = included - excluded

   selection = analysis.get("correlation_selection", {})

   pairs = [
       pair for pair in bin_pairs(result, **selection)
       if all(index in allowed for index in pair)
   ]

   print(pairs)

For the four-bin photometric-redshift example, this returns the
upper-triangular combinations of bins 0, 2 and 3.

All four original redshift distributions remain available in
the tomography object.

Published bin identifiers must be converted to the indexing
convention used by the tomography when necessary.

The same workflow applies to the spectroscopic-redshift
configuration, ``example_full_specz.yaml``.


Mathematical selection conditions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Additional selection conditions may be stored directly in
the configuration:

.. code-block:: yaml

   correlation_selection:
     topology: strict_upper
     where: "mean_z[1] - mean_z[0] > 0.2 and overlap() <= 0.15"

For combinations between distinct samples, the configuration
may instead specify:

.. code-block:: yaml

   correlation_selection:
     topology: cartesian
     where: "mean_z[0] < mean_z[1] and overlap() <= 0.2"

The selection can then be applied using:

.. code-block:: python

   pairs = bin_pairs(lens, source, **selection)

These conditions are illustrative rather than recommended
survey-specific analysis cuts.

See :ref:`bin-combination-topologies` for the complete topology
definitions and :ref:`bin-combination-expressions` for the
supported mathematical expressions.

Further examples are provided in
:doc:`/examples/analysis/selections`.

All these operations remain independent of tomography construction.
Multipole ranges, angular scale cuts, physical scale cuts and other
analysis metadata are interpreted by the downstream analysis
software.


.. dropdown:: Full photometric-redshift YAML example
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../../src/binny/surveys/configs/example_full_photoz.yaml
      :language: yaml

.. dropdown:: Full spectroscopic-redshift YAML example
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../../src/binny/surveys/configs/example_full_specz.yaml
      :language: yaml
