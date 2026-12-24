.. |logo| image:: ../../_static/assets/logo.png
   :alt: logo
   :width: 32px

|logo| Bin-index combinations
=============================

Tomographic analyses often operate on combinations of redshift
distributions rather than individual bins.

Binny separates the construction of these combinations into two
operations:

* Defining the candidate index combinations through a topology.
* Selecting combinations that satisfy a mathematical condition.

The functions :func:`binny.analysis.bin_pairs` and
:func:`binny.analysis.bin_combinations` implement these operations
without modifying the underlying tomographic distributions.


.. _bin-combination-topologies:

Tuple topologies
----------------

Consider :math:`r` slots with corresponding bin-index sets
:math:`K_1,\ldots,K_r`.

The complete set of ordered combinations is the Cartesian product

.. math::

   \mathcal{C} = K_1 \times \cdots \times K_r.

A topology restricts this set using mathematical relations between
the bin indices.


Pair topologies
~~~~~~~~~~~~~~~~

For pairs :math:`(i,j)`, Binny supports the following topologies.

.. list-table::
   :header-rows: 1
   :widths: 30 40 30
   :class: binny-table compact-table

   * - Topology
     - Condition
     - Number for :math:`N` bins
   * - ``cartesian``
     - No restriction
     - :math:`N^2`
   * - ``diagonal``
     - :math:`i=j`
     - :math:`N`
   * - ``off_diagonal``
     - :math:`i\ne j`
     - :math:`N(N-1)`
   * - ``upper``
     - :math:`i\le j`
     - :math:`N(N+1)/2`
   * - ``lower``
     - :math:`i\ge j`
     - :math:`N(N+1)/2`
   * - ``strict_upper``
     - :math:`i<j`
     - :math:`N(N-1)/2`
   * - ``strict_lower``
     - :math:`i>j`
     - :math:`N(N-1)/2`
   * - ``nondecreasing``
     - :math:`i\le j`
     - :math:`N(N+1)/2`

The counts above assume a common index domain containing
:math:`N` bins.

The following figure illustrates every topology for five bins.
Rows correspond to the first index :math:`i`, and columns
correspond to the second index :math:`j`.

Colored cells represent included combinations.

.. plot::
   :include-source: False

   import matplotlib.pyplot as plt
   import numpy as np
   from matplotlib.colors import ListedColormap, to_hex

   from binny.analysis import bin_pairs
   from binny.style import cmap, pastelize
   from binny.tomography import build_tomography

   z = np.linspace(0.0, 3.0, 501)
   nz = z**2 * np.exp(-2.0 * z)

   tomo = build_tomography(
       z,
       nz,
       np.linspace(0.0, 3.0, 6),
       method="deterministic",
   )

   keys = list(tomo.bin_indices)
   n = len(keys)

   topologies = {
       "cartesian": r"\mathrm{all}",
       "diagonal": r"i=j",
       "off_diagonal": r"i\ne j",
       "upper": r"i\leq j",
       "lower": r"i\geq j",
       "strict_upper": r"i<j",
       "strict_lower": r"i>j",
       "nondecreasing": r"i\leq j",
   }

   colors = ListedColormap(["#f1eff3", pastelize(to_hex(cmap(0.0)), 0.35)])

   fig, axes = plt.subplots(
       2, 4,
       figsize=(12, 6.5),
       layout="constrained",
   )

   for ax, (name, condition) in zip(
       axes.flat, topologies.items(), strict=True
   ):
       pairs = set(bin_pairs(tomo, topology=name))

       mask = np.array(
           [[(i, j) in pairs for j in keys] for i in keys],
           dtype=int,
       )

       ax.imshow(
           mask,
           origin="upper",
           cmap=colors,
           vmin=0,
           vmax=1,
       )

       ax.set_title(
           f"{name}\n${condition}$ ({len(pairs)} pairs)",
           fontsize=12,
       )

       ax.set_xticks(range(n), keys)
       ax.set_yticks(range(n), keys)

       ax.set_xlabel("$j$")
       ax.set_ylabel("$i$")

       ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
       ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)

       ax.grid(False)
       ax.grid(which="minor", color="white", linewidth=1.5)

       ax.tick_params(
           which="minor",
           bottom=False,
           left=False,
       )

   plt.show()


Symmetric and independent samples
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The default topology is ``cartesian``. Binny does not assume
symmetry, even when both slots refer to the same tomography.

For an observable satisfying

.. math::

   C^{ij} = C^{ji},

both the upper and lower triangular topologies provide one
representative of each unordered pair.

The inclusive triangles retain diagonal combinations, whereas
the strict triangles exclude them.

In contrast, ``off_diagonal`` retains both orientations of every
pair with unequal indices.

For distinct samples, the natural unrestricted topology is

.. math::

   \mathcal{C} = K_1 \times K_2,

with

.. math::

   |\mathcal{C}| = N_1N_2.

This need not form a square matrix.

For example, a lens sample containing five bins and a source
sample containing eight bins produces forty Cartesian pairs.

Equal numerical indices in distinct samples do not imply
equivalent redshift distributions or physical symmetry.

Restricted topologies require matching index domains. Their
physical appropriateness must be determined by the user.


Higher-order topologies
~~~~~~~~~~~~~~~~~~~~~~~

For combinations of arbitrary order, Binny supports

* ``cartesian``;
* ``diagonal``;
* ``nondecreasing``.

For a common index domain containing :math:`N` bins, these are
defined as follows.

Cartesian:

.. math::

   (i_1,\ldots,i_r)\in K^r,

with

.. math::

   |\mathcal{C}|=N^r.

Diagonal:

.. math::

   i_1=i_2=\cdots=i_r,

with

.. math::

   |\mathcal{C}|=N.

Nondecreasing:

.. math::

   i_1\le i_2\le\cdots\le i_r,

with

.. math::

   |\mathcal{C}|=\binom{N+r-1}{r}.

Nondecreasing combinations allow repeated indices and remove
permutation redundancy when all slots are interchangeable.

For pairs, ``nondecreasing`` is equivalent to ``upper``.

When the slots represent physically distinct quantities,
the Cartesian topology preserves their ordering.


.. _bin-combination-expressions:

Selection expressions
---------------------

A selection expression restricts the candidate set further:

.. math::

   \mathcal{S}
   =
   \left\{
       \boldsymbol{i}\in\mathcal{C}
       : P(\boldsymbol{i})
   \right\},

where :math:`P` is a Boolean predicate.

In Binny, this predicate is supplied through the ``where``
argument.

For example,

.. code-block:: python

   where="mean_z[1] - mean_z[0] > 0.2"

requires the mean redshift of the second selected distribution
to exceed that of the first by more than 0.2.

The indices in square brackets refer to tuple slots, not to
fixed tomographic bin identifiers.


Distribution properties
~~~~~~~~~~~~~~~~~~~~~~~

For a distribution :math:`n_i(z)`, define its integrated
amplitude as

.. math::

   A_i = \int n_i(z)\,\mathrm{d}z.

For a nonzero distribution, the corresponding normalized PDF is

.. math::

   p_i(z)=\frac{n_i(z)}{A_i}.

Its cumulative distribution is

.. math::

   F_i(z)=\int_{z_{\min}}^z p_i(t)\,\mathrm{d}t.

The following quantities are available within selection
expressions.

.. list-table::
   :header-rows: 1
   :widths: 30 70
   :class: binny-table compact-table

   * - Expression
     - Definition for slot :math:`s`
   * - ``indices[s]``
     - Bin identifier :math:`i_s`
   * - ``mean_z[s]``
     - :math:`\int z p_{i_s}(z)\,\mathrm{d}z`
   * - ``median_z[s]``
     - :math:`F_{i_s}^{-1}(0.5)`
   * - ``peak_z[s]``
     - Redshift of the maximum sampled distribution
   * - ``width[s]``
     - Central 68% interval width:
       :math:`F_{i_s}^{-1}(0.84)-F_{i_s}^{-1}(0.16)`
   * - ``norm[s]``
     - Integrated amplitude :math:`A_{i_s}`

The integrated amplitude depends on the normalization of
the supplied distributions.

For independently normalized PDFs, ``norm[s]`` is approximately
one and does not represent the fraction of galaxies assigned
to a bin.

Population fractions should instead be obtained from the
corresponding population statistics.


Mathematical operators
~~~~~~~~~~~~~~~~~~~~~~

Selection expressions support:

* Arithmetic: ``+``, ``-``, ``*``, ``/`` and ``**``.
* Absolute differences through ``abs()``.
* Comparisons and chained comparisons.
* Boolean operators: ``and``, ``or`` and ``not``.

For example,

.. code-block:: python

   where="mean_z[0] < mean_z[1]"

   where="abs(width[1] - width[0]) < 0.1"

   where="indices[0] < indices[1] < indices[2]"

Multiple conditions may be combined directly:

.. code-block:: python

   where="mean_z[1] - mean_z[0] > 0.2 and overlap() < 0.1"

Undefined numerical conditions do not retain the corresponding
combination.


.. _bin-combination-overlap:

Distribution overlap
--------------------

Overlap can provide a useful measure of similarities between
tomographic redshift distributions.

Binny implements a pointwise-minimum overlap with three
normalization choices.

These definitions apply to combinations of arbitrary order.


PDF normalization
~~~~~~~~~~~~~~~~~

The default definition independently normalizes each selected
distribution before calculating its overlap:

.. math::

   O_{\mathrm{pdf}}
   =
   \int
   \min_{1\le s\le r}
   \left[
       \frac{n_{i_s}(z)}{A_{i_s}}
   \right]
   \mathrm{d}z.

This measures the common support of the normalized probability
densities independently of their original amplitudes.

.. code-block:: python

   where="overlap(normalization='pdf') < 0.2"

Since ``pdf`` is the default, this is equivalent to

.. code-block:: python

   where="overlap() < 0.2"


Minimum-area normalization
~~~~~~~~~~~~~~~~~~~~~~~~~~

Under minimum-area normalization, the integrated pointwise
minimum is divided by the smallest individual integrated
amplitude:

.. math::

   O_{\mathrm{min\,area}}
   =
   \frac{
       \int
       \min_{1\le s\le r}
       n_{i_s}(z)\,\mathrm{d}z
   }{
       \min_{1\le s\le r} A_{i_s}
   }.

Unlike PDF normalization, the relative amplitudes of the
original curves are retained when computing the pointwise
minimum.

.. code-block:: python

   where="overlap(normalization='min_area') < 0.2"


Without normalization
~~~~~~~~~~~~~~~~~~~~~~

The unnormalized overlap is

.. math::

   O_{\mathrm{none}}
   =
   \int
   \min_{1\le s\le r}
   n_{i_s}(z)\,\mathrm{d}z.

.. code-block:: python

   where="overlap(normalization='none') < 0.2"

This quantity retains the units of the integrated distributions.


Interpretation
~~~~~~~~~~~~~~

For nonnegative, nonzero distributions, the PDF and minimum-area
definitions satisfy

.. math::

   0\le O_{\mathrm{pdf}}\le 1,

and

.. math::

   0\le O_{\mathrm{min\,area}}\le 1.

When all selected distributions have equal integrated amplitudes,

.. math::

   O_{\mathrm{pdf}}=O_{\mathrm{min\,area}}.

When all distributions are independently normalized to unit area,
all three definitions coincide.

A zero-area distribution produces zero overlap.

Distributions defined on different redshift grids are aligned
before the overlap is evaluated. The integral is computed
numerically using the trapezoidal rule.

Distribution overlap describes shared redshift support. It does
not directly measure shared galaxy identities, physical
correlations, or lensing efficiency.


User-defined metrics
--------------------

The built-in overlap definition is not intended to cover every
scientific application.

Users can provide arbitrary scalar metrics of the form

.. math::

   M(z,n_{i_1},\ldots,n_{i_r})\longrightarrow\mathbb{R}.

A metric receives a common redshift grid followed by the selected
distributions in tuple-slot order.

For example, a distance between two distributions may be
defined as

.. math::

   D(n_i,n_j)
   =
   \int |n_i(z)-n_j(z)|\,\mathrm{d}z.

The corresponding callable can be supplied directly:

.. code-block:: python

   import numpy as np
   from binny.analysis import bin_pairs

   def distance(z, a, b):
       return np.trapezoid(np.abs(a - b), z)

   pairs = bin_pairs(
       tomo,
       topology="upper",
       where="distance() > 0.1",
       metrics={"distance": distance},
   )

Custom metrics receive the supplied curve amplitudes without
automatic normalization.

Their definition, normalization, units and interpretation
are determined entirely by the user.


Further reading
---------------

See :doc:`/examples/analysis/selections` for practical
examples of topology construction, mathematical selections,
overlap diagnostics and custom metrics.
