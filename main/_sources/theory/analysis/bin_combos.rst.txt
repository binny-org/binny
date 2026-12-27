.. |logo| image:: ../../_static/assets/logo.png
   :alt: logo
   :width: 32px

|logo| Bin-index combinations
=============================

Tomographic analyses often operate on combinations of redshift
distributions rather than individual bins. Binny separates their
construction into two independent operations:

* **Combination topology:** defines the candidate index combinations
  through ordering, equality or permutation restrictions.
* **Selection predicate:** filters these candidates using mathematical
  conditions on bin indices, distribution properties or user-defined
  metrics.

The functions :func:`binny.analysis.bin_pairs` and
:func:`binny.analysis.bin_combinations` expose these operations
through the ``topology`` and ``where`` arguments, respectively,
without modifying the underlying tomographic distributions.


.. _bin-combination-topologies:

Tuple topologies
----------------

Consider a combination of order :math:`r`, with bin-index
domain :math:`K_s` associated with each slot
:math:`s=1,\ldots,r`. The unrestricted candidate set is the
Cartesian product

.. math::

   \mathcal{C}=K_1\times\cdots\times K_r.

A topology restricts this set through relations between the
indices assigned to its slots.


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

The choice of topology depends on whether the slots represent
interchangeable or physically distinct quantities. The default
Cartesian topology imposes no symmetry, even when both slots
refer to the same tomography.

For a symmetric observable, such as the angular auto- and
cross-power spectra of a single galaxy sample,

.. math::

   C_\ell^{ij}=C_\ell^{ji},

where :math:`i` and :math:`j` denote tomographic bins and
:math:`\ell` is the angular multipole, the upper or lower
triangle retains one representative of each unordered pair.
The inclusive triangles retain auto-correlations
(:math:`i=j`), whereas the strict triangles exclude them.
The off-diagonal topology retains both orientations of every
cross-correlation.

For distinct samples with index domains :math:`K_1` and
:math:`K_2`, the natural unrestricted topology is the Cartesian
product :math:`\mathcal{C}=K_1\times K_2`. If the samples
contain :math:`N_1` and :math:`N_2` bins, respectively, this
produces :math:`N_1N_2` ordered pairs and need not form a square
matrix.

Equal numerical indices in distinct samples do not imply
equivalent redshift distributions or physical symmetry.
Restricted topologies require matching index domains, but
their physical appropriateness depends on the observable.


Higher-order topologies
~~~~~~~~~~~~~~~~~~~~~~~

The same construction extends to tuples of arbitrary order.
Let :math:`r` denote the number of slots, :math:`i_s` the bin
index assigned to slot :math:`s`, and :math:`K` a common index
domain containing :math:`N` bins.

For a common index domain, the supported higher-order
topologies are summarized below.

.. list-table::
   :header-rows: 1
   :widths: 25 45 30
   :class: binny-table compact-table

   * - Topology
     - Condition
     - Number of combinations
   * - ``cartesian``
     - :math:`(i_1,\ldots,i_r)\in K^r`
     - :math:`N^r`
   * - ``diagonal``
     - :math:`i_1=i_2=\cdots=i_r`
     - :math:`N`
   * - ``nondecreasing``
     - :math:`i_1\leq i_2\leq\cdots\leq i_r`
     - :math:`\binom{N+r-1}{r}`

The Cartesian topology preserves all slot orderings, while
the diagonal topology restricts every slot to the same bin.
The nondecreasing topology allows repeated indices but removes
permutation redundancy when the slots are interchangeable.
For pairs (:math:`r=2`), it is equivalent to the upper-triangular
topology.

For distinct index domains :math:`K_s` containing :math:`N_s`
bins, the Cartesian topology instead produces
:math:`\prod_{s=1}^{r}N_s` ordered combinations.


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

The expression ``indices[s]`` refers to the bin identifier
assigned to slot :math:`s` of the candidate tuple.


.. _bin-index-separation:

Index separation and banded selections
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a pair of bin indices :math:`(i,j)`, let
:math:`d_{ij}=|i-j|` denote their absolute index separation.
A symmetric banded selection with half-bandwidth :math:`k`
retains candidates satisfying

.. math::

   \mathcal{S}_k =
   \left\{(i,j)\in\mathcal{C}: |i-j|\leq k\right\},

where :math:`k` is a nonnegative integer and :math:`\mathcal{C}`
is the candidate set defined by the chosen topology.

For consecutive bin indices, the following terminology applies.

.. list-table::
   :header-rows: 1
   :widths: 35 35 30
   :class: binny-table compact-table

   * - Selection
     - Condition
     - Half-bandwidth
   * - Diagonal
     - :math:`d_{ij}=0`
     - :math:`0`
   * - Adjacent (first off-diagonals)
     - :math:`d_{ij}=1`
     - --
   * - Second off-diagonals
     - :math:`d_{ij}=2`
     - --
   * - Tridiagonal
     - :math:`d_{ij}\leq 1`
     - :math:`1`
   * - Pentadiagonal
     - :math:`d_{ij}\leq 2`
     - :math:`2`
   * - Heptadiagonal
     - :math:`d_{ij}\leq 3`
     - :math:`3`
   * - Nonadiagonal
     - :math:`d_{ij}\leq 4`
     - :math:`4`
   * - Banded
     - :math:`d_{ij}\leq k`
     - :math:`k`
   * - Banded off-diagonal
     - :math:`0<d_{ij}\leq k`
     - :math:`k`

Adjacent selections exclude the main diagonal, whereas
tridiagonal selections include it.

For :math:`N` consecutively indexed bins and
:math:`0\leq k\leq N-1`, a Cartesian banded selection contains

.. math::

   |\mathcal{S}_k|=N(2k+1)-k(k+1).

Restricting the candidate topology to the upper triangle gives

.. math::

   |\mathcal{S}_k^{+}| =
   N(k+1)-\frac{k(k+1)}{2}.

The corresponding lower-triangular selection has the same
number of pairs.

For symmetric observables, triangular banded selections retain
one representative of each selected unordered pair.

Index separation refers to numerical bin identifiers, not
physical redshift separation or positions within an ordered
collection of nonconsecutive identifiers.

The following figure compares index-separation selections
for Cartesian and upper-triangular candidate topologies.

.. plot:: scripts/selection_examples/banded_selections.py
   :include-source: False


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


Without normalization
~~~~~~~~~~~~~~~~~~~~~~

The unnormalized overlap is

.. math::

   O_{\mathrm{none}}
   =
   \int
   \min_{1\le s\le r}
   n_{i_s}(z)\,\mathrm{d}z.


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

Custom metrics receive the supplied curve amplitudes without
automatic normalization.

Their definition, normalization, units and interpretation
are determined entirely by the user.


Further reading
---------------

See :doc:`/examples/analysis/selections` for practical
examples of topology construction, mathematical selections,
overlap diagnostics and custom metrics.
