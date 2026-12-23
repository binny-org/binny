.. |logo| image:: ../../_static/assets/logo.png
   :alt: logo
   :width: 32px

|logo| Survey presets
=====================

Binny allows survey configurations to be stored as YAML **survey
presets**. A preset groups together the parent redshift distribution,
tomographic binning scheme, uncertainty model, and optional survey
metadata such as survey area or galaxy number density.

Using a YAML preset makes it easier to keep survey configurations
consistent across forecasts, examples, and analyses.


Discovering and loading presets
-------------------------------

Built-in survey presets can be discovered and loaded through the
functional API in :mod:`binny.surveys`. The YAML files remain the
single source of truth, while users can access them by survey name.

.. code-block:: python

   from binny.surveys import (
       list_survey_configs,
       load_survey_config,
       show_survey_config,
   )

   print(list_survey_configs())

   cfg = load_survey_config("lsst")
   show_survey_config("lsst")


The configuration can be passed to ``build_survey_tomography``,
or a built-in preset can be selected directly by survey name.

.. code-block:: python

   from binny.surveys import build_survey_tomography

   source = build_survey_tomography(
       survey="lsst",
       role="source",
       year="1",
   )


By default, survey presets retain their configured redshift cutoff.
Setting ``tail_tolerance=1e-4`` in ``build_survey_tomography``, or
specifying ``z_grid.tail_tolerance`` in the YAML configuration,
optionally extends the numerical grid while preserving its original
points, resolution, and binning interval.
Explicit redshift grids and predefined tomography are unaffected.

Discovering available survey presets
------------------------------------

Binny provides discovery functions for all built-in surveys and
their available tomography presets.

.. code-block:: python

   from binny.surveys import list_surveys, list_survey_presets

   print(list_surveys())

To inspect the available presets for a particular survey:

.. code-block:: python

   for preset in list_survey_presets("desi"):
       print(preset)

The returned dictionaries describe the available presets, including
their names, roles, sample identifiers, survey years, scenarios,
and redshift types, where applicable.

The selection fields can be passed to
:func:`binny.surveys.build_survey_tomography` to construct the
corresponding tomography.

The discovery functions read the packaged survey configurations
directly and automatically include newly added presets.

Survey population statistics
----------------------------

Survey presets may include angular number densities, comoving number
densities, survey footprints and other sample properties.

Use ``survey_population_stats`` to retrieve population statistics
from a tomography result constructed with
``include_tomo_metadata=True``.

The available quantities depend on the survey configuration.
See the individual survey pages for examples.
