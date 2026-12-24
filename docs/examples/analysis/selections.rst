.. |logo| image:: ../../_static/assets/logo.png
   :alt: logo
   :width: 32px

|logo| Bin-pair selections
==========================

For the theoretical background, see :doc:`/theory/analysis/bin_combos`.

Binny provides two functions for selecting combinations of
tomographic bins:

* :func:`binny.analysis.bin_pairs` for pairs.
* :func:`binny.analysis.bin_combinations` for arbitrary-order tuples.

Both functions return lists of index tuples without modifying the
original tomography.

Selections are controlled through two arguments:

* ``topology`` defines the candidate combinations.
* ``where`` defines an optional mathematical selection condition.

See :ref:`bin-combination-topologies` for mathematical definitions
and a visual comparison of all available topologies.


Example setup
-------------

We begin by constructing five photometric-redshift bins with
overlapping true-redshift distributions.

Run this setup before the examples below.

.. code-block:: python

   import numpy as np

   from binny.analysis import bin_combinations, bin_pairs
   from binny.nz import nz_model
   from binny.tomography import build_tomography_from_spec

   z = np.linspace(0.0, 3.0, 601)

   nz = nz_model(
       "smail",
       z,
       z0=0.5,
       alpha=2.0,
       beta=1.5,
   )

   tomo = build_tomography_from_spec(
       z=z,
       nz=nz,
       tomo_spec={
           "kind": "photoz",
           "bins": {
               "scheme": "equipopulated",
               "n_bins": 5,
           },
           "uncertainties": {
               "scatter_scale": 0.05,
           },
           "normalize_bins": True,
       },
       include_tomo_metadata=True,
   )

.. plot:: scripts/selection_examples/tomographic_bins.py
   :include-source: False
   :width: 800

.. dropdown:: Show complete plotting code
   :icon: code

   .. literalinclude:: ../../scripts/selection_examples/tomographic_bins.py
      :language: python


Choosing a topology
-------------------

The default topology is Cartesian:

.. code-block:: python

   pairs = bin_pairs(tomo)

For five bins, this returns all 25 ordered pairs.

To select a different topology:

.. code-block:: python

   diagonal = bin_pairs(tomo, topology="diagonal")

   upper = bin_pairs(tomo, topology="upper")

   lower = bin_pairs(tomo, topology="lower")

   strict_upper = bin_pairs(tomo, topology="strict_upper")

   strict_lower = bin_pairs(tomo, topology="strict_lower")

   off_diagonal = bin_pairs(tomo, topology="off_diagonal")

   nondecreasing = bin_pairs(tomo, topology="nondecreasing")

The number of resulting pairs is:

.. list-table::
   :header-rows: 1
   :class: binny-table compact-table

   * - Topology
     - Number of pairs
   * - ``cartesian``
     - 25
   * - ``diagonal``
     - 5
   * - ``upper``
     - 15
   * - ``lower``
     - 15
   * - ``strict_upper``
     - 10
   * - ``strict_lower``
     - 10
   * - ``off_diagonal``
     - 20
   * - ``nondecreasing``
     - 15

For symmetric observables, the upper or lower triangle may
be used to avoid permutation redundancy.

For distinct samples, the Cartesian product generally preserves
the required ordering between the two slots.

See :ref:`bin-combination-topologies` for the corresponding
matrix representations.


Selecting by distribution properties
-------------------------------------

The ``where`` argument accepts mathematical expressions describing
the required properties of each combination.

Redshift ordering
~~~~~~~~~~~~~~~~~

Require the second distribution to have a larger mean redshift:

.. code-block:: python

   pairs = bin_pairs(
       tomo,
       where="mean_z[0] < mean_z[1]",
   )

Alternatively, use the distribution peaks:

.. code-block:: python

   pairs = bin_pairs(
       tomo,
       where="peak_z[0] < peak_z[1]",
   )

The indices in square brackets refer to the positions within
each candidate tuple.


Redshift separation
~~~~~~~~~~~~~~~~~~~

Require a minimum separation between the median redshifts:

.. code-block:: python

   pairs = bin_pairs(
       tomo,
       topology="upper",
       where="median_z[1] - median_z[0] > 0.3",
   )

For separation independent of ordering, use an absolute difference:

.. code-block:: python

   pairs = bin_pairs(
       tomo,
       where="abs(mean_z[1] - mean_z[0]) > 0.3",
   )


Distribution widths
~~~~~~~~~~~~~~~~~~~

Select distributions with similar central credible-interval widths:

.. code-block:: python

   pairs = bin_pairs(
       tomo,
       topology="strict_upper",
       where="abs(width[1] - width[0]) < 0.15",
   )

A relative condition can also be specified:

.. code-block:: python

   pairs = bin_pairs(
       tomo,
       where="0.5 < width[1] / width[0] < 2.0",
   )


Combining conditions
~~~~~~~~~~~~~~~~~~~~

Mathematical conditions can be combined directly:

.. code-block:: python

   pairs = bin_pairs(
       tomo,
       where=(
           "mean_z[1] - mean_z[0] > 0.2 "
           "and overlap() <= 0.2"
       ),
   )

See :ref:`bin-combination-expressions` for the complete
definitions of the available quantities and operators.


Comparing selections
~~~~~~~~~~~~~~~~~~~~

The following figure compares four selections applied to the
same five-bin tomography.

.. plot:: scripts/selection_examples/selection_matrices.py
   :include-source: False
   :width: 600

.. dropdown:: Show complete plotting code
   :icon: code

   .. literalinclude:: ../../scripts/selection_examples/selection_matrices.py
      :language: python


Selecting by overlap
--------------------

Select pairs with limited overlap between their normalized
redshift distributions:

.. code-block:: python

   pairs = bin_pairs(
       tomo,
       topology="upper",
       where="overlap() <= 0.2",
   )

The normalization can be changed explicitly:

.. code-block:: python

   pdf_pairs = bin_pairs(
       tomo,
       where="overlap(normalization='pdf') <= 0.2",
   )

   min_area_pairs = bin_pairs(
       tomo,
       where="overlap(normalization='min_area') <= 0.2",
   )

   raw_pairs = bin_pairs(
       tomo,
       where="overlap(normalization='none') <= 0.2",
   )

The unnormalized threshold refers to integrated distribution
amplitude rather than a dimensionless fraction.

See :ref:`bin-combination-overlap` for the mathematical
definitions.


Comparing overlap normalizations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The following example illustrates the effect of normalization
when two distributions have different shapes and amplitudes.

The first panel shows the input distributions without overlap shading.
The other panels show the pointwise minimum in bright green,
whose integrated area gives the corresponding overlap diagnostic.

.. plot:: scripts/selection_examples/overlap_normalizations.py
   :include-source: False
   :width: 950

.. dropdown:: Show complete plotting code
   :icon: code

   .. literalinclude:: ../../scripts/selection_examples/overlap_normalizations.py
      :language: python


Selecting between distinct samples
----------------------------------

When constructing combinations between two different samples,
pass the samples in the desired slot order.

For example, using LSST lens and source samples:

.. code-block:: python

   from binny.surveys import build_survey_tomography

   lens = build_survey_tomography(
       survey="lsst",
       year="1",
       role="lens",
   )

   source = build_survey_tomography(
       survey="lsst",
       year="1",
       role="source",
   )

   candidates = bin_pairs(lens, source)

   pairs = bin_pairs(
       lens,
       source,
       where="mean_z[0] < mean_z[1] and overlap() <= 0.2",
   )

The first index refers to the lens sample, and the second
refers to the source sample.

The unrestricted number of pairs is

.. math::

   N_{\mathrm{lens}}N_{\mathrm{source}}.

The redshift-ordering and overlap conditions above are
illustrative selection criteria, not prescribed physical
cuts for galaxy-galaxy lensing.


Higher-order combinations
-------------------------

Construct triplets using the same selection interface:

.. code-block:: python

   triplets = bin_combinations(tomo, order=3)

For permutation-symmetric combinations:

.. code-block:: python

   triplets = bin_combinations(
       tomo,
       order=3,
       topology="nondecreasing",
   )

Five bins produce 125 Cartesian triplets or 35 nondecreasing
triplets.

The selection expression can refer to all three slots:

.. code-block:: python

   triplets = bin_combinations(
       tomo,
       order=3,
       topology="nondecreasing",
       where="mean_z[0] < mean_z[1] < mean_z[2]",
   )

Overlap is also available for higher-order tuples:

.. code-block:: python

   triplets = bin_combinations(
       tomo,
       order=3,
       where="overlap() > 0.1",
   )

Distinct samples may be assigned to different slots:

.. code-block:: python

   triplets = bin_combinations(lens, source, source)


Visualizing triplets
~~~~~~~~~~~~~~~~~~~~~

Each column fixes the third index :math:`k`. Rows and columns within
each grid correspond to :math:`i` and :math:`j`.

The Cartesian topology includes all ordered triplets, the nondecreasing
topology retains only :math:`i \leq j \leq k`, and the final row applies
a strictly increasing mean-redshift condition.

.. plot:: scripts/selection_examples/triplet_selections.py
   :include-source: False
   :width: 1050

.. dropdown:: Show complete plotting code
   :icon: code

   .. literalinclude:: ../../scripts/selection_examples/triplet_selections.py
      :language: python


User-defined metrics
--------------------

A custom metric may be supplied as a callable accepting the
redshift grid followed by the selected distributions.

For example, the total variation distance between two
normalized PDFs is

.. math::

   D_{\mathrm{TV}}
   =
   \frac{1}{2}\int
   |p_i(z)-p_j(z)|\,\mathrm{d}z.

.. code-block:: python

   def tv_distance(z, a, b):
       area_a = np.trapezoid(a, z)
       area_b = np.trapezoid(b, z)

       if area_a <= 0 or area_b <= 0:
           return np.nan

       p = a / area_a
       q = b / area_b

       return 0.5 * np.trapezoid(np.abs(p - q), z)

   pairs = bin_pairs(
       tomo,
       topology="strict_upper",
       where="tv() > 0.75",
       metrics={"tv": tv_distance},
   )

The metric name ``tv`` is local to this selection call.

No global registration is required.

Custom metrics receive the selected distributions on a common
redshift grid. Their normalization and scientific interpretation
are determined by the user.


Selecting using external diagnostics
-------------------------------------

Not every selection criterion is a property of the redshift
distributions alone.

For example, population fractions can be obtained from the
tomography metadata and used to select combinations:

.. code-block:: python

   from binny.analysis import population_stats

   population = population_stats(
       tomo.bins,
       tomo.metadata,
   )

   fractions = population["fractions"]

   pairs = [
       (i, j)
       for i, j in bin_pairs(tomo, topology="upper")
       if min(fractions[i], fractions[j]) >= 0.15
   ]

This approach can also be used with externally calculated
diagnostic matrices, covariance information, or other
analysis-specific quantities.


.. _bin-selection-visual-examples:

Visual examples
---------------

These examples combine tomographic distributions, diagnostic
matrices and bin-pair selections.

For readability, the following figures use one-based display
labels, while the underlying bin indices retain their original
numbering.


Lens--source overlap filtering
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This example illustrates a diagnostic-driven workflow for
**between-sample pair selection**, which commonly appears in analyses
such as galaxy-galaxy lensing.

The top panel shows the **lens and source tomographic bins** in
redshift space. Lens bins are displayed with dashed hatched curves,
while source bins are shown as solid filled curves.

The first matrix shows the **candidate lens-source topology**,
constructed as the full Cartesian product of lens and source bins.
Each cell represents a possible pair of lens bin :math:`i` and source
bin :math:`j`.

The middle matrix shows the **normalized min-overlap diagnostic**
between the two samples. Each entry measures the fraction of overlap
between the corresponding lens and source bin curves. Larger values
indicate greater overlap in redshift support.

The final matrix shows the **result of applying an overlap threshold**.
Pairs whose overlap exceeds the chosen limit are marked as excluded,
leaving only the combinations that satisfy the diagnostic criterion.


.. plot:: scripts/selection_examples/lens_source_overlap.py
   :include-source: False
   :width: 1100

.. dropdown:: Show complete plotting code
   :icon: code

   .. literalinclude:: ../../scripts/selection_examples/lens_source_overlap.py
      :language: python


Leakage-based filtering
~~~~~~~~~~~~~~~~~~~~~~~

This example demonstrates diagnostic-driven filtering for
**within-sample bin pairs**, which arises in analyses such as galaxy
clustering.

The top panel shows the tomographic **lens-bin redshift distributions**.

The first matrix shows the **candidate pair topology**, constructed
from the upper-triangular set of unique bin pairs, including
auto-correlations. The lower triangle is masked to emphasize that only
unique pairs are considered.

The middle matrix shows the **symmetrized leakage diagnostic**. For
each pair of bins, the diagnostic takes the larger of the two
directional leakage values. This measures the degree to which galaxies
from one bin contaminate another.

The final matrix shows the **pairs retained after applying a leakage
threshold**. Off-diagonal pairs with leakage above the chosen limit are
excluded, while auto-correlations are always kept.


.. plot:: scripts/selection_examples/leakage_selection.py
   :include-source: False
   :width: 1100

.. dropdown:: Show complete plotting code
   :icon: code

   .. literalinclude:: ../../scripts/selection_examples/leakage_selection.py
      :language: python


Population-fraction filtering
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This example illustrates filtering based on **population statistics**
rather than the shapes of the bin curves.

The top panel shows the tomographic **lens-bin redshift
distributions**, along with the fraction of galaxies contained in each
bin.

The first matrix again shows the **candidate set of unique bin pairs**,
including auto-correlations.

The middle matrix shows the **pairwise minimum bin-fraction
diagnostic**. For each pair of bins, the value corresponds to the
smaller of the two galaxy fractions. This highlights pairs that
involve poorly populated bins.

The final matrix shows the **result of applying a minimum population
threshold**. Pairs whose minimum bin fraction falls below the chosen
limit are excluded, leaving only pairs built from sufficiently
populated bins.


.. plot:: scripts/selection_examples/population_selection.py
   :include-source: False
   :width: 1100

.. dropdown:: Show complete plotting code
   :icon: code

   .. literalinclude:: ../../scripts/selection_examples/population_selection.py
      :language: python
