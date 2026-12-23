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

   ['des', 'desi', 'euclid', 'kids', 'lsst', 'roman']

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
   des
   desi
   euclid
   kids
   lsst
   roman
