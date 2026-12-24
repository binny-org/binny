Surveys
=======

Examples for working with survey configurations, redshift
distributions, tomography and survey population statistics.

Discover available surveys
--------------------------

Binny provides built-in survey configurations containing redshift
distributions, tomography specifications, and observational metadata.

List all available surveys:

.. code-block:: python

   from binny.surveys import list_surveys

   print(list_surveys())

.. code-block:: text

   ['4most', 'des', 'desi', 'euclid', 'hsc', 'kids', 'lsst', 'roman', 'spherex']

Inspect the available presets for any survey:

.. code-block:: python

   from pprint import pprint
   from binny.surveys import list_survey_presets

   pprint(list_survey_presets("desi"))

To discover every available survey and its presets:

.. code-block:: python

   from pprint import pprint
   from binny.surveys import list_surveys, list_survey_presets

   for survey in list_surveys():
       presets = list_survey_presets(survey)
       print(f"{survey.upper()}: {len(presets)} presets")
       pprint(presets)

The returned dictionaries contain the available sample identifiers,
roles, survey years, scenarios, descriptive names, and redshift types,
where specified in the configuration.

To inspect the complete configuration of a survey, including its
redshift models and observational metadata:

.. code-block:: python

   from binny.surveys import show_survey_config

   show_survey_config("desi")

All discovery functions read the packaged configurations directly.
New surveys and presets are automatically included.

Survey examples
---------------

.. toctree::
   :maxdepth: 1

   survey_presets
   4most
   des
   desi
   euclid
   hsc
   kids
   lsst
   roman
   spherex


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

Analysis metadata can be used directly with the existing Binny
correlation-selection functionality when explicitly requested.

The optional ``correlation_selection`` mapping follows the specification
accepted by ``BinComboFilter.select``. It may contain a topology and
an ordered sequence of filtering criteria.

For example, a user may select particular tomographic bins and restrict
their correlation combinations:

.. code-block:: yaml

   sample_properties:
     analysis:
       example:
         bin_numbering: zero_based
         excluded_bins: [1]
         correlation_selection:
           topology:
             name: pairs_upper_triangle

The following example loads the full photometric-redshift configuration
and explicitly constructs the desired correlation pairs.

.. code-block:: python

   from copy import deepcopy

   from binny.analysis import make_bin_combo_filter
   from binny.surveys import build_survey_tomography

   result = build_survey_tomography(
       config_file="example_full_photoz.yaml",
       year="1",
       role="source",
   )

   analysis = result.spec["sample_properties"]["analysis"]["example"]

   included = set(analysis.get("included_bins", result.bins))
   excluded = set(analysis.get("excluded_bins", []))

   keys = [
       i for i in result.bins
       if i in included and i not in excluded
   ]

   selection = deepcopy(analysis["correlation_selection"])
   selection["topology"]["keys"] = keys

   pairs = (
       make_bin_combo_filter(result)
       .select(selection)
       .values()
   )

   print(pairs)

The example returns the upper-triangular correlation combinations
of bins 0, 2 and 3. All four original tomographic distributions
remain available in the tomography object.

The example uses Binny's zero-based bin indices. Published bin
identifiers following a different numbering convention must be
converted before passing them to the correlation-selection API.

When both inclusion and exclusion lists are supplied, the code
above retains their difference: included bins that are not excluded.

The same workflow applies to the full spectroscopic-redshift
configuration, ``example_full_specz.yaml``.

Explicit topology keys may also be supplied directly within the
selection specification:

.. code-block:: yaml

   correlation_selection:
     topology:
       name: pairs_cartesian
       keys:
         - [0, 2]
         - [1, 3]

Here the two key lists refer to the two distinct samples supplied
to the bin-combination filter.

Additional filters, including overlap-based and redshift-ordering
criteria, can be specified using the existing combination-filter
specification.

All these operations are independent of tomography construction.
Multipole ranges, angular scale cuts and physical scale cuts remain
descriptive metadata for downstream analysis software.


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
