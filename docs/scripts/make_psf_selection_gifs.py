"""Generate animations illustrating Gaussian PSF-dependent galaxy selection."""

from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Ellipse

from binny.calibration import (
    fit_smail_params_from_mock,
    resolution_factor,
    selected_number_density_from_mock,
    shear_selection_weight,
)
from binny.nz import nz_model, sample_redshifts_from_nz
from binny.style import get_colors
from binny.utils.geometry import (
    axis_ratio_to_ellipticity,
    ellipticity_to_axis_ratio,
    fwhm_to_hlr,
)
from binny.utils.types import FloatArray

HERE = Path(__file__).resolve().parent
OUTDIR = HERE.parent / "_static" / "animations"
OUTDIR.mkdir(parents=True, exist_ok=True)

DPI = 300
FPS = 10
N_STEPS = 40
FIGSIZE = (11.5, 5.2)
DEFAULT_FONTSIZE = 19

R_MIN = 0.3
WIDTH = 0.05
AREA_DEG2 = 1.0
MAGLIM = 26.0

plt.rcParams.update(
    {
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "font.size": DEFAULT_FONTSIZE,
        "axes.titlesize": DEFAULT_FONTSIZE,
        "axes.labelsize": DEFAULT_FONTSIZE,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.fontsize": 15,
        "figure.titlesize": DEFAULT_FONTSIZE,
        "axes.linewidth": 2.0,
        "axes.grid": False,
        "axes.autolimit_mode": "data",
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.width": 2.0,
        "ytick.major.width": 2.0,
        "xtick.major.size": 6,
        "ytick.major.size": 6,
        "legend.frameon": True,
        "legend.framealpha": 1.0,
        "legend.facecolor": "white",
        "legend.edgecolor": "black",
        "legend.fancybox": False,
        "figure.autolayout": False,
        "figure.constrained_layout.use": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "standard",
    }
)

COLORS = get_colors(6, pastel_amount=0.45)

(
    COLOR_PURPLE,
    COLOR_BLUE,
    COLOR_TEAL,
    COLOR_GREEN,
    COLOR_LIME,
    COLOR_YELLOW,
) = COLORS

FWHM = np.linspace(0.2, 1.2, N_STEPS)
HLR = fwhm_to_hlr(FWHM)

FRAMES = list(range(N_STEPS)) + list(range(N_STEPS - 2, 0, -1))

Z_GRID = np.linspace(0.0, 6.0, 1500)
SIZE_GRID = np.linspace(0.0, 1.5, 500)

rng = np.random.default_rng(42)

parent_nz = nz_model(
    "smail",
    Z_GRID,
    alpha=2.0,
    beta=1.5,
    z0=0.65,
    normalize=True,
)

z = sample_redshifts_from_nz(
    Z_GRID,
    parent_nz,
    100_000,
    rng=rng,
)

mag = 22.5 + 2.0 * z + rng.normal(0.0, 0.8, z.size)

r_gal = 0.65 / (1.0 + z) ** 1.3 * rng.lognormal(0.0, 0.35, z.size)

q = rng.uniform(0.2, 1.0, z.size)
ellipticity = axis_ratio_to_ellipticity(q)


def style_axes(ax: Axes) -> None:
    """Apply the standard Binny animation axis styling.

    Args:
        ax: Matplotlib axes to style.
    """
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(2.0)
        spine.set_color("black")

    ax.tick_params(
        axis="both",
        which="both",
        direction="in",
        top=True,
        right=True,
        width=2.0,
        length=6,
    )

    ax.grid(False)
    ax.set_autoscale_on(False)


def make_figure() -> tuple[Figure, Axes, Axes]:
    """Create two panels with fixed subplot positions.

    Returns:
        Figure and its two axes.
    """
    fig, (ax_left, ax_right) = plt.subplots(
        1,
        2,
        figsize=FIGSIZE,
        layout="none",
    )

    fig.subplots_adjust(
        left=0.10,
        right=0.97,
        bottom=0.17,
        top=0.80,
        wspace=0.35,
    )

    for ax in (ax_left, ax_right):
        style_axes(ax)

    return fig, ax_left, ax_right


def save_animation(
    fig: Figure,
    update: Callable[[int], tuple[Artist, ...]],
    filename: str,
) -> None:
    """Save an infinitely repeating forward-backward animation.

    Args:
        fig: Matplotlib figure.
        update: Function updating the animation artists.
        filename: Output GIF filename.
    """
    update(0)
    fig.canvas.draw()

    positions = [ax.get_position().frozen() for ax in fig.axes]

    for ax, position in zip(fig.axes, positions, strict=True):
        ax.set_position(position)

    animation = FuncAnimation(
        fig,
        update,
        frames=FRAMES,
        interval=1000 / FPS,
        blit=False,
        repeat=True,
        repeat_delay=0,
        cache_frame_data=False,
    )

    outfile = OUTDIR / filename

    animation.save(
        outfile,
        writer=PillowWriter(fps=FPS),
        dpi=DPI,
    )

    plt.close(fig)
    print(f"Saved animation to: {outfile}")


def fit_nz(
    redshifts: FloatArray,
    weights: FloatArray | None = None,
    x0: tuple[float, float, float] = (2.0, 1.5, 0.65),
) -> tuple[FloatArray, tuple[float, float, float]]:
    """Fit and evaluate a weighted Smail redshift distribution.

    Args:
        redshifts: Individual galaxy redshifts.
        weights: Optional galaxy selection weights.
        x0: Initial Smail parameter guess.

    Returns:
        Normalized redshift distribution and fitted parameters.

    Raises:
        RuntimeError: If the Smail fit fails.
    """
    result = fit_smail_params_from_mock(
        redshifts,
        weights=weights,
        x0=x0,
    )

    if not result["ok"]:
        raise RuntimeError(f"Smail fit failed: {result}")

    params = result["params"]

    nz = nz_model(
        "smail",
        Z_GRID,
        normalize=True,
        **params,
    )

    np.testing.assert_allclose(
        np.trapezoid(nz, Z_GRID),
        1.0,
    )

    return nz, (
        params["alpha"],
        params["beta"],
        params["z0"],
    )


def calculate_selection(
    maglim: float,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Calculate redshift distributions and densities across PSF sizes.

    Args:
        maglim: Limiting apparent magnitude.

    Returns:
        Parent distribution, selected distributions, and selected
        number densities in inverse square arcminutes.
    """
    selected = mag <= maglim

    z_sel = z[selected]
    mag_sel = mag[selected]
    r_sel = r_gal[selected]
    e_sel = ellipticity[selected]

    parent, x0 = fit_nz(z_sel)

    curves = []
    densities = []

    for fwhm, hlr in zip(FWHM, HLR, strict=True):
        weights = shear_selection_weight(
            r_sel,
            r_psf=fwhm,
            ellipticity=e_sel,
            psf_size_kind="fwhm",
            r_min=R_MIN,
            width=WIDTH,
        )

        weights_hlr = shear_selection_weight(
            r_sel,
            r_psf=hlr,
            ellipticity=e_sel,
            psf_size_kind="hlr",
            r_min=R_MIN,
            width=WIDTH,
        )

        np.testing.assert_allclose(weights, weights_hlr)

        nz, x0 = fit_nz(z_sel, weights, x0)
        curves.append(nz)

        density = selected_number_density_from_mock(
            mag_sel,
            r_sel,
            maglim=maglim,
            r_psf=fwhm,
            area_deg2=AREA_DEG2,
            ellipticity=e_sel,
            psf_size_kind="fwhm",
            selection_kind="sigmoid",
            r_min=R_MIN,
            width=WIDTH,
        )

        np.testing.assert_allclose(
            density,
            weights.sum() / (3600.0 * AREA_DEG2),
        )

        densities.append(density)

    densities = np.asarray(densities)

    assert np.all(np.diff(densities) <= 1e-12)

    print(f"PASS: Selection and Smail fits for maglim={maglim:.1f}")

    return parent, np.asarray(curves), densities


def seeing_title(i: int) -> str:
    """Format equivalent Gaussian PSF size conventions.

    Args:
        i: Index of the current PSF size.

    Returns:
        Formatted animation title.
    """
    return (
        rf"$\mathrm{{FWHM}}={FWHM[i]:.2f}$ arcsec"
        rf"   |   $\mathrm{{HLR}}={HLR[i]:.2f}$ arcsec"
    )


def animate_psf_seeing(
    parent: FloatArray,
    curves: FloatArray,
) -> None:
    """Animate PSF geometry and the corresponding redshift distribution.

    Args:
        parent: Magnitude-limited parent redshift distribution.
        curves: Fitted PSF-selected redshift distributions.
    """
    fig, ax_gal, ax_nz = make_figure()
    fig.subplots_adjust(wspace=0.15, top=0.83)

    ax_gal.set_aspect("equal", adjustable="box")
    ax_gal.set_xlim(-0.8, 0.8)
    ax_gal.set_ylim(-0.8, 0.8)
    ax_gal.set_xlabel(r"$x$ [arcsec]")
    ax_gal.set_ylabel(r"$y$ [arcsec]")

    galaxy = Ellipse(
        (0.0, 0.0),
        width=0.8,
        height=0.4,
        facecolor=COLOR_TEAL,
        edgecolor="black",
        linewidth=2.0,
        alpha=0.8,
        label="Galaxy HLR",
        zorder=5,
    )

    psf = Circle(
        (0.0, 0.0),
        radius=HLR[0],
        facecolor=COLOR_PURPLE,
        edgecolor="black",
        linewidth=2.0,
        linestyle="--",
        alpha=0.35,
        label="PSF HLR",
        zorder=10,
    )

    ax_gal.add_patch(galaxy)
    ax_gal.add_patch(psf)
    ax_gal.legend(loc="upper right")

    ax_nz.set_xlim(0.0, 3.0)
    ax_nz.set_ylim(0.0, 1.12 * max(parent.max(), curves.max()))
    ax_nz.set_xlabel(r"Redshift $z$")
    ax_nz.set_ylabel(r"Normalized $n(z)$")

    ax_nz.plot(
        Z_GRID,
        parent,
        color="black",
        linestyle="--",
        linewidth=2.0,
        label="Parent",
        zorder=20,
    )

    fill = ax_nz.fill_between(
        Z_GRID,
        0.0,
        curves[0],
        color=COLOR_TEAL,
        alpha=0.6,
        linewidth=0.0,
        zorder=10,
    )

    (line,) = ax_nz.plot(
        Z_GRID,
        curves[0],
        color="black",
        linewidth=2.0,
        label="PSF-selected fit",
        zorder=30,
    )

    ax_nz.axhline(
        0.0,
        color="black",
        linewidth=2.0,
        zorder=100,
    )

    ax_nz.legend(loc="upper right")

    title = fig.suptitle(
        seeing_title(0),
        x=0.5,
        y=0.92,
    )

    def update(i: int) -> tuple[Artist, ...]:
        """Update PSF geometry and the fitted distribution."""
        nonlocal fill

        psf.set_radius(HLR[i])

        fill.remove()
        fill = ax_nz.fill_between(
            Z_GRID,
            0.0,
            curves[i],
            color=COLOR_TEAL,
            alpha=0.6,
            linewidth=0.0,
            zorder=10,
        )

        line.set_ydata(curves[i])
        title.set_text(seeing_title(i))

        return psf, fill, line, title

    save_animation(fig, update, "psf_seeing_sweep.gif")


def animate_psf_resolution() -> None:
    """Animate resolution factors and shear-selection weights."""
    fig, ax_r, ax_w = make_figure()
    fig.subplots_adjust(top=0.83)

    e_values = (0.0, 0.4, 0.8)

    ax_r.set_ylabel(r"Resolution factor $R$")

    ax_w.set_ylabel(r"Selection weight $w$")

    for ax in (ax_r, ax_w):
        ax.set_xlim(0.0, 1.5)
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel(r"Galaxy semi-major HLR [arcsec]")
        ax.set_xticks([0.0, 0.5, 1.0, 1.5])
        ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])

    ax_r.axhline(
        R_MIN,
        color="black",
        linestyle=":",
        linewidth=1.8,
        label=r"$R_{\rm min}$",
        zorder=1,
    )

    resolution_lines = []

    for e, color in zip(
        e_values,
        (COLOR_PURPLE, COLOR_TEAL, COLOR_LIME),
        strict=True,
    ):
        (line,) = ax_r.plot(
            SIZE_GRID,
            np.zeros_like(SIZE_GRID),
            color=color,
            linewidth=2.8,
            label=rf"$e={e:.1f}$",
            zorder=10,
        )

        resolution_lines.append(line)

    (hard_line,) = ax_w.plot(
        SIZE_GRID,
        np.zeros_like(SIZE_GRID),
        color=COLOR_PURPLE,
        linestyle="--",
        linewidth=2.8,
        drawstyle="steps-post",
        label="Hard",
        zorder=20,
    )

    (smooth_line,) = ax_w.plot(
        SIZE_GRID,
        np.zeros_like(SIZE_GRID),
        color=COLOR_TEAL,
        linewidth=2.8,
        label="Sigmoid",
        zorder=30,
    )

    fill = ax_w.fill_between(
        SIZE_GRID,
        0.0,
        np.zeros_like(SIZE_GRID),
        color=COLOR_TEAL,
        alpha=0.6,
        linewidth=0.0,
        zorder=10,
    )

    ax_r.legend(loc="lower right")
    legend = ax_w.legend(
        loc="lower right",
        title=r"$e=0.4$",
        frameon=True,
        framealpha=1.0,
        facecolor="white",
        edgecolor="black",
        title_fontsize=15,
    )
    legend.set_zorder(1000)

    title = fig.suptitle(
        seeing_title(0),
        x=0.5,
        y=0.92,
    )

    def update(i: int) -> tuple[Artist, ...]:
        """Update resolution and selection curves."""
        nonlocal fill

        for e, line in zip(e_values, resolution_lines, strict=True):
            resolution = resolution_factor(
                SIZE_GRID,
                FWHM[i],
                ellipticity=e,
                psf_size_kind="fwhm",
            )

            line.set_ydata(resolution)

        kwargs = {
            "r_psf": FWHM[i],
            "ellipticity": 0.4,
            "psf_size_kind": "fwhm",
            "r_min": R_MIN,
        }

        hard = shear_selection_weight(
            SIZE_GRID,
            kind="hard",
            **kwargs,
        )

        smooth = shear_selection_weight(
            SIZE_GRID,
            kind="sigmoid",
            width=WIDTH,
            **kwargs,
        )

        hard_line.set_ydata(hard)
        smooth_line.set_ydata(smooth)

        fill.remove()
        fill = ax_w.fill_between(
            SIZE_GRID,
            0.0,
            smooth,
            color=COLOR_TEAL,
            alpha=0.6,
            linewidth=0.0,
            zorder=10,
        )

        title.set_text(seeing_title(i))

        return (
            *resolution_lines,
            hard_line,
            smooth_line,
            fill,
            title,
        )

    save_animation(fig, update, "psf_resolution_sweep.gif")


def animate_psf_ellipticity() -> None:
    """Animate the effect of a circular Gaussian PSF on galaxy ellipticity."""
    from matplotlib.colors import ListedColormap, PowerNorm

    e_values = np.linspace(0.0, 0.85, N_STEPS)

    a = 0.45
    fwhm = 0.7
    p = float(fwhm_to_hlr(fwhm))

    b_values = a * ellipticity_to_axis_ratio(e_values)
    a_obs = np.hypot(a, p)
    b_obs_values = np.hypot(b_values, p)

    e_obs_values = (a_obs - b_obs_values) / (a_obs + b_obs_values)

    resolutions = np.asarray(
        [
            float(
                resolution_factor(
                    a,
                    fwhm,
                    ellipticity=e,
                    psf_size_kind="fwhm",
                )
            )
            for e in e_values
        ]
    )

    np.testing.assert_allclose(
        resolutions,
        (a**2 + b_values**2) / (a_obs**2 + b_obs_values**2),
    )

    assert np.all(e_obs_values <= e_values + 1e-12)

    xy = np.linspace(-1.0, 1.0, 500)
    xx, yy = np.meshgrid(xy, xy)

    intrinsic_profiles = []
    observed_profiles = []

    for b, b_obs in zip(b_values, b_obs_values, strict=True):
        intrinsic = (
            np.log(2.0) / (np.pi * a * b) * np.exp(-np.log(2.0) * ((xx / a) ** 2 + (yy / b) ** 2))
        )

        observed = (
            np.log(2.0)
            / (np.pi * a_obs * b_obs)
            * np.exp(-np.log(2.0) * ((xx / a_obs) ** 2 + (yy / b_obs) ** 2))
        )

        intrinsic_profiles.append(intrinsic)
        observed_profiles.append(observed)

    intrinsic_profiles = np.asarray(intrinsic_profiles)
    observed_profiles = np.asarray(observed_profiles)

    pastel_cmap = ListedColormap(
        get_colors(256, pastel_amount=0.45),
        name="binny_psf_pastel",
    )

    norm_intrinsic = PowerNorm(
        gamma=0.4,
        vmin=0.0,
        vmax=float(intrinsic_profiles.max()),
    )

    norm_observed = PowerNorm(
        gamma=0.4,
        vmin=0.0,
        vmax=float(observed_profiles.max()),
    )

    fig = plt.figure(figsize=FIGSIZE, layout="none")

    ax_intrinsic = fig.add_axes([0.09, 0.19, 0.32, 0.61])
    ax_observed = fig.add_axes([0.51, 0.19, 0.32, 0.61])

    cax_intrinsic = fig.add_axes([0.41, 0.19, 0.018, 0.61])
    cax_observed = fig.add_axes([0.83, 0.19, 0.018, 0.61])

    ax_intrinsic.set_title("Intrinsic galaxy", pad=12)
    ax_observed.set_title("Observed galaxy", pad=12)

    for ax in (ax_intrinsic, ax_observed):
        style_axes(ax)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-1.0, 1.0)
        ax.set_xlabel(r"$x$ [arcsec]")
        ax.set_ylabel(r"$y$ [arcsec]")
        ax.set_xticks([-1.0, 0.0, 1.0])
        ax.set_yticks([-1.0, 0.0, 1.0])

    half_pixel = 0.5 * (xy[1] - xy[0])

    extent = (
        xy[0] - half_pixel,
        xy[-1] + half_pixel,
        xy[0] - half_pixel,
        xy[-1] + half_pixel,
    )

    image_intrinsic = ax_intrinsic.imshow(
        intrinsic_profiles[0],
        extent=extent,
        origin="lower",
        cmap=pastel_cmap,
        norm=norm_intrinsic,
        interpolation="bilinear",
    )

    image_observed = ax_observed.imshow(
        observed_profiles[0],
        extent=extent,
        origin="lower",
        cmap=pastel_cmap,
        norm=norm_observed,
        interpolation="bilinear",
    )

    intrinsic_hlr = Ellipse(
        (0.0, 0.0),
        width=2.0 * a,
        height=2.0 * b_values[0],
        facecolor="none",
        edgecolor="black",
        linewidth=2.0,
        label="Half-light contour",
        zorder=20,
    )

    observed_hlr = Ellipse(
        (0.0, 0.0),
        width=2.0 * a_obs,
        height=2.0 * b_obs_values[0],
        facecolor="none",
        edgecolor="black",
        linewidth=2.0,
        label="Half-light contour",
        zorder=20,
    )

    ax_intrinsic.add_patch(intrinsic_hlr)
    ax_observed.add_patch(observed_hlr)

    for image, cax in (
        (image_intrinsic, cax_intrinsic),
        (image_observed, cax_observed),
    ):
        colorbar = fig.colorbar(image, cax=cax)

        colorbar.ax.tick_params(
            labelsize=12,
            direction="in",
            width=1.5,
            length=5,
        )

        colorbar.outline.set_linewidth(2.0)

    text_kwargs = {
        "ha": "right",
        "va": "top",
        "fontsize": 17,
        "bbox": {
            "facecolor": "white",
            "edgecolor": "black",
            "alpha": 1.0,
            "boxstyle": "square,pad=0.3",
        },
        "zorder": 30,
    }

    intrinsic_text = ax_intrinsic.text(
        0.96,
        0.96,
        "",
        transform=ax_intrinsic.transAxes,
        **text_kwargs,
    )

    observed_text = ax_observed.text(
        0.96,
        0.96,
        "",
        transform=ax_observed.transAxes,
        **text_kwargs,
    )

    title = fig.suptitle("", x=0.5, y=0.98)

    def update(i: int) -> tuple[Artist, ...]:
        """Update galaxy profiles, half-light contours and ellipticities."""
        image_intrinsic.set_data(intrinsic_profiles[i])
        image_observed.set_data(observed_profiles[i])

        intrinsic_hlr.set_height(2.0 * b_values[i])
        observed_hlr.set_height(2.0 * b_obs_values[i])

        intrinsic_text.set_text(rf"$e_{{\rm int}}={e_values[i]:.2f}$")

        observed_text.set_text(rf"$e_{{\rm obs}}={e_obs_values[i]:.2f}$")

        title.set_text(
            rf"PSF FWHM $={fwhm:.2f}$ arcsec"
            rf"   |   $R={resolutions[i]:.2f}$"
        )

        return (
            image_intrinsic,
            image_observed,
            intrinsic_hlr,
            observed_hlr,
            intrinsic_text,
            observed_text,
            title,
        )

    save_animation(fig, update, "psf_ellipticity_sweep.gif")


def animate_psf_depth_selection(
    maglims: tuple[float, ...],
    curves: FloatArray,
    densities: FloatArray,
) -> None:
    """Animate the joint effects of survey depth and PSF size.

    Args:
        maglims: Limiting apparent magnitudes.
        curves: Fitted distributions for each depth and PSF size.
        densities: Selected number densities for each depth and PSF size.
    """
    fig, ax_nz, ax_density = make_figure()
    fig.subplots_adjust(top=0.83)

    depth_colors = (
        COLOR_PURPLE,
        COLOR_TEAL,
        COLOR_LIME,
    )

    ax_nz.set_xlim(0.0, 3.0)
    ax_nz.set_ylim(0.0, 1.12 * curves.max())
    ax_nz.set_xlabel(r"Redshift $z$")
    ax_nz.set_ylabel(r"Normalized $n(z)$")

    ax_density.set_xlim(FWHM.min(), FWHM.max())
    ax_density.set_ylim(0.0, 1.12 * densities.max())
    ax_density.set_xlabel("PSF FWHM [arcsec]")
    ax_density.set_ylabel(r"$n_{\rm selected}$ [$\mathrm{arcmin}^{-2}$]")

    nz_lines = []
    markers = []

    for j, (maglim, color) in enumerate(zip(maglims, depth_colors, strict=True)):
        label = rf"$m_{{\rm lim}}={maglim:.0f}$"

        (line,) = ax_nz.plot(
            Z_GRID,
            curves[j, 0],
            color=color,
            linewidth=2.8,
            label=label,
            zorder=10 + j,
        )

        nz_lines.append(line)

        ax_density.plot(
            FWHM,
            densities[j],
            color=color,
            linewidth=2.8,
            zorder=10 + j,
        )

        (marker,) = ax_density.plot(
            [FWHM[0]],
            [densities[j, 0]],
            marker="o",
            markerfacecolor=color,
            markeredgecolor="black",
            markeredgewidth=1.8,
            markersize=10,
            linestyle="none",
            zorder=30,
        )

        markers.append(marker)

    cursor = ax_density.axvline(
        FWHM[0],
        color="black",
        linestyle=":",
        linewidth=1.8,
        zorder=1,
    )

    ax_nz.legend(loc="upper right")

    title = fig.suptitle(
        seeing_title(0),
        x=0.5,
        y=0.92,
    )

    def update(i: int) -> tuple[Artist, ...]:
        """Update redshift curves and selected density markers."""
        for j, (line, marker) in enumerate(zip(nz_lines, markers, strict=True)):
            line.set_ydata(curves[j, i])

            marker.set_data(
                [FWHM[i]],
                [densities[j, i]],
            )

        cursor.set_xdata([FWHM[i], FWHM[i]])
        title.set_text(seeing_title(i))

        return *nz_lines, *markers, cursor, title

    save_animation(fig, update, "psf_depth_selection_sweep.gif")


def main() -> None:
    """Calculate shared selection models and generate all four GIFs."""
    maglims = (24.0, 25.0, MAGLIM)

    results = {maglim: calculate_selection(maglim) for maglim in maglims}

    parent, curves, _ = results[MAGLIM]

    animate_psf_seeing(parent, curves)
    animate_psf_resolution()
    animate_psf_ellipticity()

    depth_curves = np.asarray([results[maglim][1] for maglim in maglims])

    depth_densities = np.asarray([results[maglim][2] for maglim in maglims])

    assert np.all(np.diff(depth_densities, axis=0) >= -1e-12)

    animate_psf_depth_selection(
        maglims,
        depth_curves,
        depth_densities,
    )

    print("All four PSF animations generated successfully.")


if __name__ == "__main__":
    main()
