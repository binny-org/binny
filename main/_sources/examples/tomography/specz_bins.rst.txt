.. |logo| image:: ../../_static/assets/logo.png
   :alt: logo
   :width: 32px

|logo| Spectroscopic bins
=========================

For the theoretical background, see :doc:`/theory/binning/uncertainties/specz`.

This page shows simple, executable examples of how to build
**spectroscopic tomographic redshift bins** from a parent distribution
using :class:`binny.tomography.Tomography`.

Compared with photometric binning, spectroscopic binning usually assumes
much smaller redshift uncertainties. As a result, the tomographic bins
stay much closer to their ideal boundaries, while still allowing small
amounts of broadening or bin mixing when a spectroscopic uncertainty
model is included.

The main ideas illustrated are:

- building spec-z bins from a parent :math:`n(z)`,
- comparing binning schemes,
- changing the number of bins,
- varying spectroscopic uncertainty terms,
- and inspecting the returned result.

All plotting examples below are executable via ``.. plot::``.


Basic spectroscopic binning
---------------------------

We begin with a simple spectroscopic tomographic setup using a Smail
parent distribution, equipopulated binning, and a small spectroscopic
scatter term.

.. plot::
   :include-source: True
   :width: 640

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.style import palette, get_colors
   from binny.nz import nz_model
   from binny.tomography import build_tomography_from_spec

   def plot_bins(ax, z, bin_dict, title, xmin=0, xmax=1):
       keys = sorted(bin_dict.keys())
       colors = (
           palette[:len(keys)]
           if len(keys) <= len(palette)
           else get_colors(len(keys))
       )

       for i, (color, key) in enumerate(zip(colors, keys, strict=True)):
           curve = np.asarray(bin_dict[key], dtype=float)
           ax.fill_between(
               z,
               0.0,
               curve,
               color=color,
               alpha=0.65,
               linewidth=0.0,
               zorder=10 + i,
           )
           ax.plot(
               z,
               curve,
               color="k",
               linewidth=1.5,
               zorder=20 + i,
           )

       ax.plot(z, np.zeros_like(z), color="k", linewidth=1.5, zorder=1000)
       ax.set_title(title)
       ax.set_xlabel("Redshift $z$")
       ax.set_ylabel(r"Normalized $n_i(z)$")
       ax.set_xlim(xmin, xmax)


   z = np.linspace(0.0, 1.0, 500)

   nz = nz_model(
       "smail",
       z,
       z0=0.12,
       alpha=2.0,
       beta=1.5,
       normalize=True,
   )

   specz_spec = {
       "kind": "specz",
       "bins": {
           "scheme": "equipopulated",
           "n_bins": 6,
           "range": (0.05, 0.8),
       },
       "normalize_bins": True,
   }

   specz_result = build_tomography_from_spec(z=z, nz=nz, tomo_spec=specz_spec)

   fig, ax = plt.subplots(figsize=(8.2, 4.8))
   plot_bins(
       ax,
       z,
       specz_result.bins,
       title="Spec-z binning: 6 equipopulated bins",
       xmax=0.5
   )
   plt.tight_layout()


Changing the binning scheme
---------------------------

As in the photometric case, the choice of binning scheme affects where
the tomographic boundaries are placed. Below we compare equidistant and
equipopulated spectroscopic bins using the same uncertainty setup.

.. plot::
   :include-source: True
   :width: 760

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.style import palette, get_colors
   from binny.nz import nz_model
   from binny.tomography import build_tomography_from_spec

   def plot_bins(ax, z, bin_dict, title, xmin=0, xmax=1):
       keys = sorted(bin_dict.keys())
       colors = (
           palette[:len(keys)]
           if len(keys) <= len(palette)
           else get_colors(len(keys))
       )

       for i, (color, key) in enumerate(zip(colors, keys, strict=True)):
           curve = np.asarray(bin_dict[key], dtype=float)
           ax.fill_between(z, 0.0, curve, color=color, alpha=0.65, linewidth=0.0, zorder=10 + i)
           ax.plot(z, curve, color="k", linewidth=1.5, zorder=20 + i)

       ax.plot(z, np.zeros_like(z), color="k", linewidth=1.5, zorder=1000)
       ax.set_title(title)
       ax.set_xlabel("Redshift $z$")
       ax.set_xlim(xmin, xmax)


   z = np.linspace(0.0, 1.0, 500)

   nz = nz_model(
       "smail",
       z,
       z0=0.12,
       alpha=2.0,
       beta=1.5,
       normalize=True,
   )

   equidistant_spec = {
       "kind": "specz",
       "bins": {
           "scheme": "equidistant",
           "n_bins": 6,
           "range": (0.05, 0.8),
       },
       "normalize_bins": True,
   }

   equipopulated_spec = {
       "kind": "specz",
       "bins": {
           "scheme": "equipopulated",
           "n_bins": 6,
           "range": (0.05, 0.8),
       },
       "normalize_bins": True,
   }

   equidistant_result = build_tomography_from_spec(
       z=z,
       nz=nz,
       tomo_spec=equidistant_spec,
   )
   equipopulated_result = build_tomography_from_spec(
       z=z,
       nz=nz,
       tomo_spec=equipopulated_spec,
   )

   fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), sharey=True)

   plot_bins(axes[0], z, equidistant_result.bins, "Equidistant")
   axes[0].set_ylabel(r"Normalized $n_i(z)$")

   plot_bins(axes[1], z, equipopulated_result.bins, "Equipopulated", xmax=0.5)

   plt.tight_layout()


Changing the number of bins
---------------------------

Increasing ``n_bins`` gives a finer tomographic partition.
For spectroscopic binning, the bin edges remain much sharper than in
the photo-z case because the redshift uncertainties are much smaller.

.. plot::
   :include-source: True
   :width: 760

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.style import palette, get_colors
   from binny.nz import nz_model
   from binny.tomography import build_tomography_from_spec

   def plot_bins(ax, z, bin_dict, title, xmin=0, xmax=1):
       keys = sorted(bin_dict.keys())
       colors = (
           palette[:len(keys)]
           if len(keys) <= len(palette)
           else get_colors(len(keys))
       )

       for i, (color, key) in enumerate(zip(colors, keys, strict=True)):
           curve = np.asarray(bin_dict[key], dtype=float)
           ax.fill_between(z, 0.0, curve, color=color, alpha=0.65, linewidth=0.0, zorder=10 + i)
           ax.plot(z, curve, color="k", linewidth=1.5, zorder=20 + i)

       ax.plot(z, np.zeros_like(z), color="k", linewidth=1.5, zorder=1000)
       ax.set_title(title)
       ax.set_xlabel("Redshift $z$")
       ax.set_xlim(xmin, xmax)


   z = np.linspace(0.0, 1.0, 500)

   nz = nz_model(
       "smail",
       z,
       z0=0.12,
       alpha=2.0,
       beta=1.5,
       normalize=True,
   )

   common_bin_uncertainties = {
       "completeness": 1.0,
   }

   three_bin_spec = {
       "kind": "specz",
       "bins": {
           "scheme": "equipopulated",
           "n_bins": 3,
           "range": (0.05, 0.8),
       },
       "uncertainties": common_bin_uncertainties,
       "normalize_bins": True,
   }

   five_bin_spec = {
       "kind": "specz",
       "bins": {
           "scheme": "equipopulated",
           "n_bins": 5,
           "range": (0.05, 0.8),
       },
       "uncertainties": common_bin_uncertainties,
       "normalize_bins": True,
   }

   three_bin_result = build_tomography_from_spec(z=z, nz=nz, tomo_spec=three_bin_spec)
   five_bin_result = build_tomography_from_spec(z=z, nz=nz, tomo_spec=five_bin_spec)

   fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))

   plot_bins(axes[0], z, three_bin_result.bins, "3 bins", xmax=0.5)
   axes[0].set_ylabel(r"Normalized $n_i(z)$")

   plot_bins(axes[1], z, five_bin_result.bins, "5 bins", xmax=0.5)

   plt.tight_layout()


Spectroscopic uncertainties
---------------------------

The uncertainty parameters can also be used in the spectroscopic case, even
though the corresponding values are usually much smaller than in photo-z
binning.

Spectroscopic scatter
~~~~~~~~~~~~~~~~~~~~~

This parameter sets the width of the measurement uncertainty in the
spectroscopic redshift estimate. Although spectroscopic redshifts are typically
very precise, a nonzero ``specz_scatter`` slightly broadens the observed
redshift distribution, which smooths the bin edges and introduces a small
overlap between neighboring tomographic bins.

.. plot::
   :include-source: True
   :width: 760

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.style import palette, get_colors
   from binny.nz import nz_model
   from binny.tomography import build_tomography_from_spec

   def plot_bins(ax, z, bin_dict, title, xmin=0, xmax=1):
       keys = sorted(bin_dict.keys())
       colors = (
           palette[:len(keys)]
           if len(keys) <= len(palette)
           else get_colors(len(keys))
       )

       for i, (color, key) in enumerate(zip(colors, keys, strict=True)):
           curve = np.asarray(bin_dict[key], dtype=float)
           ax.fill_between(z, 0.0, curve, color=color, alpha=0.65, linewidth=0.0, zorder=10 + i)
           ax.plot(z, curve, color="k", linewidth=1.5, zorder=20 + i)

       ax.plot(z, np.zeros_like(z), color="k", linewidth=1.5, zorder=1000)
       ax.set_title(title)
       ax.set_xlabel("Redshift $z$")
       ax.set_xlim(xmin, xmax)


   z = np.linspace(0.0, 1.0, 500)

   nz = nz_model(
       "smail",
       z,
       z0=0.12,
       alpha=2.0,
       beta=1.5,
       normalize=True,
   )

   low_scatter_spec = {
       "kind": "specz",
       "bins": {
           "scheme": "equipopulated",
           "n_bins": 4,
       },
       "uncertainties": {
           "completeness": [1.0, 1.0, 1.0, 1.0],
           "specz_scatter": [0.0005, 0.0005, 0.00075, 0.001],
       },
       "normalize_bins": True,
   }

   high_scatter_spec = {
       "kind": "specz",
       "bins": {
           "scheme": "equipopulated",
           "n_bins": 4,
       },
       "uncertainties": {
           "completeness": [1.0, 1.0, 1.0, 1.0],
           "specz_scatter": [0.003, 0.003, 0.004, 0.005],
       },
       "normalize_bins": True,
   }

   low_scatter = build_tomography_from_spec(z=z, nz=nz, tomo_spec=low_scatter_spec)
   high_scatter = build_tomography_from_spec(
       z=z,
       nz=nz,
       tomo_spec=high_scatter_spec,
   )

   fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), sharey=True)

   plot_bins(axes[0], z, low_scatter.bins, "Low spec-z scatter", xmax=0.5)
   axes[0].set_ylabel(r"Normalized $n_i(z)$")

   plot_bins(axes[1], z, high_scatter.bins, "High spec-z scatter", xmax=0.5)

   plt.tight_layout()


Completeness
~~~~~~~~~~~~

This parameter gives the fraction of galaxies in each bin that are
successfully observed and assigned a reliable spectroscopic redshift.
A value of ``1`` means that all galaxies in the bin are retained, while
lower values reduce the amplitude of the corresponding tomographic
distribution to reflect incomplete sampling.

.. plot::
   :include-source: True
   :width: 760

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.style import palette, get_colors
   from binny.nz import nz_model
   from binny.tomography import build_tomography_from_spec

   def plot_bins(ax, z, bin_dict, title, xmin=0, xmax=1):
       keys = sorted(bin_dict.keys())
       colors = (
           palette[:len(keys)]
           if len(keys) <= len(palette)
           else get_colors(len(keys))
       )

       for i, (color, key) in enumerate(zip(colors, keys, strict=True)):
           curve = np.asarray(bin_dict[key], dtype=float)
           ax.fill_between(z, 0.0, curve, color=color, alpha=0.65, linewidth=0.0, zorder=10 + i)
           ax.plot(z, curve, color="k", linewidth=1.5, zorder=20 + i)

       ax.plot(z, np.zeros_like(z), color="k", linewidth=1.5, zorder=1000)
       ax.set_title(title)
       ax.set_xlabel("Redshift $z$")
       ax.set_xlim(xmin, xmax)


   z = np.linspace(0.0, 1.0, 500)

   nz = nz_model(
       "smail",
       z,
       z0=0.12,
       alpha=2.0,
       beta=1.5,
       normalize=True,
   )

   complete_spec = {
       "kind": "specz",
       "bins": {
           "scheme": "equipopulated",
           "n_bins": 4,
       },
       "uncertainties": {
           "completeness": 1,  # all bins have full completeness
       },
       "normalize_bins": True,
   }

   reduced_completeness_spec = {
       "kind": "specz",
       "bins": {
           "scheme": "equipopulated",
           "n_bins": 4,
       },
       "uncertainties": {
           "completeness": [1.0, 0.9, 0.75, 0.7],
       },
       "normalize_bins": True,
   }

   complete_result = build_tomography_from_spec(z=z, nz=nz, tomo_spec=complete_spec)
   reduced_result = build_tomography_from_spec(
       z=z,
       nz=nz,
       tomo_spec=reduced_completeness_spec,
   )

   fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), sharey=True)

   plot_bins(
      axes[0],
      z,
      complete_result.bins,
      "Completeness: all unity",
      xmax=0.5
   )
   axes[0].set_ylabel(r"Normalized $n_i(z)$")

   plot_bins(
      axes[1],
      z,
      reduced_result.bins,
      "Lower completeness at high $z$",
      xmax=0.5
   )

   plt.tight_layout()


Catastrophic misassignment
~~~~~~~~~~~~~~~~~~~~~~~~~~

This parameter sets the fraction of galaxies whose spectroscopic
redshift assignment fails catastrophically. These galaxies are then
redistributed into other bins according to the chosen leakage model.
Increasing ``catastrophic_frac`` therefore increases mixing between
otherwise well-separated tomographic bins.

.. plot::
   :include-source: True
   :width: 760

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.style import palette, get_colors
   from binny.nz import nz_model
   from binny.tomography import build_tomography_from_spec

   def plot_bins(ax, z, bin_dict, title, xmin=0, xmax=1):
       keys = sorted(bin_dict.keys())
       colors = (
           palette[:len(keys)]
           if len(keys) <= len(palette)
           else get_colors(len(keys))
       )

       for i, (color, key) in enumerate(zip(colors, keys, strict=True)):
           curve = np.asarray(bin_dict[key], dtype=float)
           ax.fill_between(z, 0.0, curve, color=color, alpha=0.65, linewidth=0.0, zorder=10 + i)
           ax.plot(z, curve, color="k", linewidth=1.5, zorder=20 + i)

       ax.plot(z, np.zeros_like(z), color="k", linewidth=1.5, zorder=1000)
       ax.set_title(title)
       ax.set_xlabel("Redshift $z$")
       ax.set_xlim(xmin, xmax)


   z = np.linspace(0.0, 1.0, 500)

   nz = nz_model(
       "smail",
       z,
       z0=0.12,
       alpha=2.0,
       beta=1.5,
       normalize=True,
   )

   no_catastrophic_spec = {
       "kind": "specz",
       "bins": {
           "scheme": "equipopulated",
           "n_bins": 4,
       },
       "uncertainties": {
           "completeness": 1,
           "catastrophic_frac": [0.0, 0.0, 0.0, 0.0],
           "specz_scatter": [0.001, 0.001, 0.0015, 0.002],
       },
       "normalize_bins": True,
   }

   catastrophic_spec = {
       "kind": "specz",
       "bins": {
           "scheme": "equipopulated",
           "n_bins": 4,
       },
       "uncertainties": {
           "completeness": 1,
           "catastrophic_frac": [0.05, 0.1, 0.15, 0.2],
           "leakage_model": "neighbor",
           "specz_scatter": [0.001, 0.001, 0.0015, 0.002],
       },
       "normalize_bins": True,
   }

   no_catastrophic_result = build_tomography_from_spec(
       z=z,
       nz=nz,
       tomo_spec=no_catastrophic_spec,
   )
   catastrophic_result = build_tomography_from_spec(
       z=z,
       nz=nz,
       tomo_spec=catastrophic_spec,
   )

   fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), sharey=True)

   plot_bins(
       axes[0],
       z,
       no_catastrophic_result.bins,
       "No catastrophic reassignment",
       xmax=0.5
   )
   axes[0].set_ylabel(r"Normalized $n_i(z)$")

   plot_bins(
       axes[1],
       z,
       catastrophic_result.bins,
       "Increasing catastrophic fraction",
       xmax=0.5
   )

   plt.tight_layout()


Leakage model
~~~~~~~~~~~~~

This parameter defines how galaxies affected by catastrophic redshift
failures are redistributed across bins. The ``neighbor`` model moves
misassigned galaxies mainly into adjacent bins, while ``uniform``
spreads them across all bins with equal probability.

.. plot::
   :include-source: True
   :width: 760

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.style import palette, get_colors
   from binny.nz import nz_model
   from binny.tomography import build_tomography_from_spec

   def plot_bins(ax, z, bin_dict, title, xmin=0, xmax=1):
       keys = sorted(bin_dict.keys())
       colors = (
           palette[:len(keys)]
           if len(keys) <= len(palette)
           else get_colors(len(keys))
       )

       for i, (color, key) in enumerate(zip(colors, keys, strict=True)):
           curve = np.asarray(bin_dict[key], dtype=float)
           ax.fill_between(z, 0.0, curve, color=color, alpha=0.65, linewidth=0.0, zorder=10 + i)
           ax.plot(z, curve, color="k", linewidth=1.5, zorder=20 + i)

       ax.plot(z, np.zeros_like(z), color="k", linewidth=1.5, zorder=1000)
       ax.set_title(title)
       ax.set_xlabel("Redshift $z$")
       ax.set_xlim(xmin, xmax)


   z = np.linspace(0.0, 1.0, 500)

   nz = nz_model(
       "smail",
       z,
       z0=0.12,
       alpha=2.0,
       beta=1.5,
       normalize=True,
   )

   neighbor_spec = {
       "kind": "specz",
       "bins": {
           "scheme": "equipopulated",
           "n_bins": 4,
       },
       "uncertainties": {
           "completeness": [1.0, 1.0, 1.0, 1.0],
           "catastrophic_frac": [0.0, 0.05, 0.1, 0.15],
           "leakage_model": "neighbor",
           "specz_scatter": [0.001, 0.001, 0.0015, 0.002],
       },
       "normalize_bins": True,
   }

   uniform_spec = {
       "kind": "specz",
       "bins": {
           "scheme": "equipopulated",
           "n_bins": 4,
       },
       "uncertainties": {
           "completeness": [1.0, 1.0, 1.0, 1.0],
           "catastrophic_frac": [0.0, 0.05, 0.1, 0.15],
           "leakage_model": "uniform",
           "specz_scatter": [0.001, 0.001, 0.0015, 0.002],
       },
       "normalize_bins": True,
   }

   neighbor_result = build_tomography_from_spec(z=z, nz=nz, tomo_spec=neighbor_spec)
   uniform_result = build_tomography_from_spec(z=z, nz=nz, tomo_spec=uniform_spec)

   fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), sharey=True)

   plot_bins(axes[0], z, neighbor_result.bins, "Leakage model: neighbor", xmax=0.5)
   axes[0].set_ylabel(r"Normalized $n_i(z)$")

   plot_bins(axes[1], z, uniform_result.bins, "Leakage model: uniform", xmax=0.5)

   plt.tight_layout()


Per-bin versus shared uncertainties
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Spectroscopic uncertainty parameters can also be supplied either as a
single value applied across all tomographic bins or as a list with one
value per bin. This is useful when comparing a simplified global model
with a more realistic bin-dependent one.

The example below compares a shared spectroscopic scatter and
completeness model with a per-bin version of the same setup.

.. plot::
   :include-source: True
   :width: 760

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.style import palette, get_colors
   from binny.nz import nz_model
   from binny.tomography import build_tomography_from_spec

   def plot_bins(ax, z, bin_dict, title, xmin=0, xmax=1):
       keys = sorted(bin_dict.keys())
       colors = (
           palette[:len(keys)]
           if len(keys) <= len(palette)
           else get_colors(len(keys))
       )

       for i, (color, key) in enumerate(zip(colors, keys, strict=True)):
           curve = np.asarray(bin_dict[key], dtype=float)
           ax.fill_between(
               z,
               0.0,
               curve,
               color=color,
               alpha=0.65,
               linewidth=0.0,
               zorder=10 + i,
           )
           ax.plot(
               z,
               curve,
               color="k",
               linewidth=1.5,
               zorder=20 + i,
           )

       ax.plot(z, np.zeros_like(z), color="k", linewidth=1.5, zorder=1000)
       ax.set_title(title)
       ax.set_xlabel("Redshift $z$")
       ax.set_xlim(xmin, xmax)


   z = np.linspace(0.0, 1.0, 500)

   nz = nz_model(
       "smail",
       z,
       z0=0.12,
       alpha=2.0,
       beta=1.5,
       normalize=True,
   )

   shared_uncertainty_spec = {
       "kind": "specz",
       "bins": {
           "scheme": "equipopulated",
           "n_bins": 4,
       },
       "uncertainties": {
           "completeness": 0.95,
           "catastrophic_frac": 0.05,
           "leakage_model": "neighbor",
           "specz_scatter": 0.0015,
       },
       "normalize_bins": True,
   }

   per_bin_uncertainty_spec = {
       "kind": "specz",
       "bins": {
           "scheme": "equipopulated",
           "n_bins": 4,
       },
       "uncertainties": {
           "completeness": [1.0, 0.98, 0.92, 0.85],
           "catastrophic_frac": [0.0, 0.02, 0.05, 0.08],
           "leakage_model": "neighbor",
           "specz_scatter": [0.0008, 0.001, 0.0015, 0.002],
       },
       "normalize_bins": True,
   }

   shared_result = build_tomography_from_spec(
       z=z,
       nz=nz,
       tomo_spec=shared_uncertainty_spec,
   )
   per_bin_result = build_tomography_from_spec(
       z=z,
       nz=nz,
       tomo_spec=per_bin_uncertainty_spec,
   )

   fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), sharey=True)

   plot_bins(axes[0], z, shared_result.bins, "Shared uncertainty values", xmax=0.5)
   axes[0].set_ylabel(r"Normalized $n_i(z)$")

   plot_bins(axes[1], z, per_bin_result.bins, "Per-bin uncertainty values", xmax=0.5)

   plt.tight_layout()


Unified spectroscopic uncertainty model
---------------------------------------

This example combines several spectroscopic uncertainty terms in one
setup: per-bin completeness, catastrophic redshift failures, a leakage
model, and small spectroscopic scatter. In practice, this is often a
more realistic configuration than varying one ingredient at a time,
because real spectroscopic samples can be affected by several effects
simultaneously.

The example below uses per-bin values for completeness,
``catastrophic_frac``, and ``specz_scatter``.

.. plot::
   :include-source: True
   :width: 700

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.style import palette, get_colors
   from binny.nz import nz_model
   from binny.tomography import build_tomography_from_spec

   def plot_bins(ax, z, bin_dict, title, xmin=0, xmax=1):
       keys = sorted(bin_dict.keys())
       colors = (
           palette[:len(keys)]
           if len(keys) <= len(palette)
           else get_colors(len(keys))
       )

       for i, (color, key) in enumerate(zip(colors, keys, strict=True)):
           curve = np.asarray(bin_dict[key], dtype=float)
           ax.fill_between(
               z,
               0.0,
               curve,
               color=color,
               alpha=0.65,
               linewidth=0.0,
               zorder=10 + i,
           )
           ax.plot(
               z,
               curve,
               color="k",
               linewidth=1.8,
               zorder=20 + i,
           )

       ax.plot(z, np.zeros_like(z), color="k", linewidth=1.8, zorder=1000)
       ax.set_title(title)
       ax.set_xlabel("Redshift $z$")
       ax.set_ylabel(r"Normalized $n_i(z)$")
       ax.set_xlim(xmin, xmax)


   z = np.linspace(0.0, 1.0, 500)

   nz = nz_model(
       "smail",
       z,
       z0=0.12,
       alpha=2.0,
       beta=1.5,
       normalize=True,
   )

   unified_uncertainty_spec = {
       "kind": "specz",
       "bins": {
           "scheme": "equipopulated",
           "n_bins": 4,
       },
       "uncertainties": {
           "completeness": [1.0, 0.97, 0.92, 0.85],
           "catastrophic_frac": [0.0, 0.02, 0.05, 0.08],
           "leakage_model": "neighbor",
           "specz_scatter": [0.008, 0.01, 0.015, 0.052],
       },
       "normalize_bins": True,
   }

   unified_result = build_tomography_from_spec(
       z=z,
       nz=nz,
       tomo_spec=unified_uncertainty_spec,
   )

   fig, ax = plt.subplots(figsize=(8.6, 4.9))
   plot_bins(
       ax,
       z,
       unified_result.bins,
       title="Unified spec-z uncertainty model",
       xmax=0.5
   )
   plt.tight_layout()


Inspecting the returned bins
----------------------------

The object returned by :func:`binny.tomography.build_tomography_from_spec` stores the
parent distribution, the resolved specification, and the tomographic bin
curves. You can inspect these contents directly before using the result
elsewhere.

.. plot::
   :include-source: True
   :width: 520

   import numpy as np

   from binny.nz import nz_model
   from binny.tomography import build_tomography_from_spec


   z = np.linspace(0.0, 1.0, 500)

   nz = nz_model(
       "smail",
       z,
       z0=0.12,
       alpha=2.0,
       beta=1.5,
       normalize=True,
   )

   specz_spec = {
       "kind": "specz",
       "bins": {
           "scheme": "equipopulated",
           "n_bins": 4,
       },
       "uncertainties": {
           "completeness": [1.0, 0.95, 0.9, 0.85],
           "catastrophic_frac": [0.0, 0.05, 0.1, 0.15],
           "leakage_model": "neighbor",
           "specz_scatter": [0.001, 0.001, 0.0015, 0.002],
       },
       "normalize_bins": True,
   }

   specz_result = build_tomography_from_spec(z=z, nz=nz, tomo_spec=specz_spec)

   print("Bin keys:")
   print(list(specz_result.bins.keys()))
   print()
   print("Parent shape:", specz_result.nz.shape)
   first_key = sorted(specz_result.bins.keys())[0]
   print("First bin shape:", specz_result.bins[first_key].shape)
   print("Resolved kind:", specz_result.spec["kind"])
   print("Resolved scheme:", specz_result.spec["bins"]["scheme"])
   print("Resolved n_bins:", specz_result.spec["bins"]["n_bins"])


Conditional spectroscopic-redshift probability density
------------------------------------------------------

The continuous spectroscopic measurement model can be evaluated directly
without constructing tomographic bins using
:func:`~binny.binning.specz.specz_probability_density`.

The following examples illustrate the conditional density
:math:`p(z_{\mathrm{sp}}\mid z)` for different measurement-scatter
prescriptions.


Constant and redshift-dependent scatter
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For constant scatter, the Gaussian measurement density has the same
width at every true redshift.
For redshift-dependent scatter, the width increases with true redshift
according to the selected scatter parameters.

.. plot::
   :include-source: True
   :width: 760

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.binning import specz_probability_density
   from binny.style import get_colors

   z = np.array([0.2, 0.5, 0.8])
   z_sp = np.linspace(0.0, 1.0, 5001)

   constant = specz_probability_density(
       z[:, None],
       z_sp[None, :],
       specz_scatter=0.005,
   )

   evolving = specz_probability_density(
       z[:, None],
       z_sp[None, :],
       sigma0=0.001,
       sigma1=0.003,
   )

   colors = get_colors(len(z))

   fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)

   for i, color in enumerate(colors):
       axes[0].plot(
           z_sp,
           constant[i],
           color=color,
           label=rf"$z={z[i]:.1f}$",
       )
       axes[1].plot(
           z_sp,
           evolving[i],
           color=color,
           label=rf"$z={z[i]:.1f}$",
       )

   axes[0].set_title("Constant scatter")
   axes[1].set_title("Redshift-dependent scatter")
   axes[0].set_ylabel(r"$p(z_{\mathrm{sp}}\mid z)$")

   for ax in axes:
       ax.set_xlabel(r"Spectroscopic redshift $z_{\mathrm{sp}}$")
       ax.legend(frameon=False)
       ax.set_xlim(0.1, 0.9)

   plt.tight_layout()


Two-dimensional conditional density
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Evaluating the density on broadcast redshift grids reveals the
relationship between true and measured spectroscopic redshift.

The density is concentrated around the diagonal
:math:`z_{\mathrm{sp}}=z`, reflecting the unbiased Gaussian
measurement model.

.. plot::
   :include-source: True
   :width: 600

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.binning import specz_probability_density
   from binny.style import cmap

   z = np.linspace(0.0, 1.0, 501)
   z_sp = np.linspace(-0.05, 1.05, 1001)

   density = specz_probability_density(
       z[:, None],
       z_sp[None, :],
       sigma0=0.003,
       sigma1=0.005,
   )

   fig, ax = plt.subplots(figsize=(7, 5.5))

   mesh = ax.pcolormesh(
       z,
       z_sp,
       density.T,
       shading="auto",
       cmap=cmap,
   )

   ax.plot(
       z,
       z,
       color="k",
       linestyle="--",
       linewidth=0.8,
       alpha=0.6,
   )

   ax.set_xlabel(r"True redshift $z$")
   ax.set_ylabel(r"Spectroscopic redshift $z_{\mathrm{sp}}$")
   ax.set_title("Conditional spectroscopic-redshift density")

   fig.colorbar(mesh, ax=ax, label=r"$p(z_{\mathrm{sp}}\mid z)$")

   plt.tight_layout()

The continuous density describes measurement scatter only.
Completeness and catastrophic bin reassignment are handled separately
by the spectroscopic tomographic response model.


Notes
-----

- These examples use :func:`binny.tomography.build_tomography_from_spec` with a compact
  ``tomo_spec`` mapping.
- When building bins from arrays, pass all three pieces explicitly:
  ``z``, ``nz``, and ``tomo_spec``.
- In the spectroscopic case, the supported uncertainty terms follow the
  spec-z schema, such as ``completeness``, ``catastrophic_frac``,
  ``leakage_model``, and ``specz_scatter``.
- The plotting style here uses filled tomographic curves with black outlines,
  matching the photometric examples and broader Binny visual style.
- The scheme names used in the API are ``equidistant`` and
  ``equipopulated``.
