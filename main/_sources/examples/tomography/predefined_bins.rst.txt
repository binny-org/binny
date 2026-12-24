Predefined bins
===============

For the theoretical background, see :doc:`/theory/tomography/tomography`.

Binny can load tomographic redshift distributions that were constructed
externally. This is useful when the bin curves come from a measurement,
simulation, collaboration data product, or another analysis pipeline.

Unlike photo-z and spec-z tomography, predefined bins are not passed through
an assignment model and are not re-binned. The supplied curves are validated
and returned directly.

Loading predefined bins from a file
-----------------------------------

Suppose a text file contains a shared redshift grid followed by one column for
each tomographic bin:

.. code-block:: text

   z bin_0 bin_1 bin_2
   0.00 0.0000 0.0000 0.0000
   0.01 0.0012 0.0000 0.0000
   0.02 0.0048 0.0001 0.0000
   ...
   2.99 0.0000 0.0001 0.0020
   3.00 0.0000 0.0000 0.0000

The corresponding survey configuration can define a predefined tomography
entry:

.. code-block:: yaml

   name: predefined_example

   tomography:
     - role: source
       sample: external_source_sample
       name: externally supplied source bins
       kind: predefined

       bins:
         scheme: predefined

         source:
           path: predefined_bins.txt
           z_col: z
           bin_cols:
             0: bin_0
             1: bin_1
             2: bin_2

         normalize_bins: false
         norm_method: trapezoid

Relative file paths are resolved from Binny's packaged survey-data directory.
An absolute path may also be supplied.

The bins can then be loaded through the standard tomography API:

.. code-block:: python

   from binny.surveys import build_survey_tomography

   result = build_survey_tomography(
       config_file="predefined_example.yaml",
       role="source",
       sample="external_source_sample",
       include_tomo_metadata=True,
   )

   print(sorted(result.bins))
   print(result.z.shape)

   for bin_index, curve in result.bins.items():
       print(bin_index, curve.shape)

Inspecting the result
---------------------

The returned tomography object stores its redshift grid, bin curves,
and metadata as attributes. Diagnostic statistics are computed using
standalone functions:

.. code-block:: python

   from binny.analysis import (
       shape_stats,
       population_stats,
   )

   shape_statistics = shape_stats(result.z, result.bins)
   population_statistics = population_stats(result.bins, result.metadata)

   print(shape_statistics["per_bin"])
   print(population_statistics["fractions"])

Population statistics require tomography metadata, so
``include_tomo_metadata=True`` must be used when building the bins.

Normalizing the supplied bins
-----------------------------

Set ``normalize_bins: true`` to normalize every returned bin independently:

.. code-block:: yaml

   bins:
     scheme: predefined

     source:
       path: predefined_bins.txt
       z_col: z
       bin_cols:
         0: bin_0
         1: bin_1
         2: bin_2

     normalize_bins: true
     norm_method: simpson

With this option, each returned curve satisfies

.. math::

   \int n_i(z)\,\mathrm{d}z = 1.

Building directly from arrays
-----------------------------

Predefined tomography can also be constructed directly from arrays without a
configuration file:

.. code-block:: python

   import numpy as np

   from binny.tomography import build_predefined_tomography

   z = np.linspace(0.0, 2.0, 201)

   bins = {
       0: 1.4 * np.exp(-0.5 * ((z - 0.45) / 0.18) ** 2),
       1: 0.9 * np.exp(-0.5 * ((z - 1.05) / 0.24) ** 2),
       2: 0.6 * np.exp(-0.5 * ((z - 1.60) / 0.20) ** 2),
   }

   result = build_predefined_tomography(
       z=z,
       bins=bins,
       normalize_bins=False,
       include_metadata=True,
   )

   print(sorted(result.bins))

   for bin_index, curve in result.bins.items():
       print(bin_index, curve.shape)


Visualizing predefined bins
---------------------------

The example below constructs three externally supplied tomographic
redshift distributions and compares the original curves with their
independently normalized counterparts.

Without normalization, the curves retain their original amplitudes and
relative integrated populations. With normalization enabled, each bin
has unit integral while preserving its redshift distribution shape.

.. plot::
   :include-source: True
   :width: 760

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.style import palette
   from binny.tomography import build_predefined_tomography


   z = np.linspace(0.0, 2.0, 500)

   bins = {
       0: 1.4 * np.exp(-0.5 * ((z - 0.45) / 0.18) ** 2),
       1: 0.9 * np.exp(-0.5 * ((z - 1.05) / 0.24) ** 2),
       2: 0.6 * np.exp(-0.5 * ((z - 1.60) / 0.20) ** 2),
   }

   original = build_predefined_tomography(
       z=z,
       bins=bins,
       normalize_bins=False,
       include_metadata=True,
   )

   normalized = build_predefined_tomography(
       z=z,
       bins=bins,
       normalize_bins=True,
       include_metadata=True,
   )


   def plot_bins(ax, result, title):
       keys = sorted(result.bins)
       colors = palette[::2]

       for i, (color, key) in enumerate(zip(colors, keys, strict=True)):
           curve = result.bins[key]

           ax.fill_between(
               result.z,
               0.0,
               curve,
               color=color,
               alpha=0.65,
               linewidth=0.0,
               zorder=10 + i,
           )

           ax.plot(
               result.z,
               curve,
               color="k",
               linewidth=1.5,
               zorder=20 + i,
           )

       ax.plot(
           result.z,
           np.zeros_like(result.z),
           color="k",
           linewidth=1.5,
           zorder=1000,
       )

       ax.set_title(title)
       ax.set_xlabel("Redshift $z$")
       ax.set_xlim(0.0, 2.0)
       ax.set_ylim(bottom=0.0)


   fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))

   plot_bins(axes[0], original, "Original predefined bins")
   plot_bins(axes[1], normalized, "Normalized predefined bins")

   axes[0].set_ylabel(r"$n_i(z)$")
   axes[1].set_ylabel(r"Normalized $n_i(z)$")

   plt.tight_layout()

The original curves retain their relative integrated populations,
whereas the normalized curves describe only the redshift distribution
shape within each bin.

When population information is needed alongside normalized curves,
retain the tomography metadata by setting ``include_metadata=True``.

File format requirements
------------------------

The input file must satisfy the following requirements:

* The redshift grid must be one-dimensional and strictly increasing.
* Every bin curve must have the same shape as the redshift grid.
* Bin values must be finite and non-negative.
* Bin indices must be integers.
* Each bin must have a positive integrated population.
* Named and positional column selectors must not be mixed.

For a headerless table, integer column positions may be used instead:

.. code-block:: yaml

   source:
     path: predefined_bins.txt
     z_col: 0
     bin_cols:
       0: 1
       1: 2
       2: 3

The optional ``n_bins`` field can be used to validate the number of loaded
columns:

.. code-block:: yaml

   bins:
     scheme: predefined
     n_bins: 3

     source:
       path: predefined_bins.txt
       z_col: z
       bin_cols:
         0: bin_0
         1: bin_1
         2: bin_2

Binny raises an error if ``n_bins`` does not match the number of bin columns
loaded from the file.
