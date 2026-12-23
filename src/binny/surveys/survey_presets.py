"""Helpers for working with built-in Binny survey configurations.

This module provides a small public interface for discovering, loading, and
displaying the survey YAML files distributed with Binny. These helpers let users
access survey presets such as LSST, DESI, or Roman by name, without needing to
know where the YAML files live inside the installed package.

The returned configurations use the same dictionary structure as the YAML files
and can be used with ``build_survey_tomography``.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml

import binny.surveys.config_utils as cu
from binny.analysis import population_stats
from binny.nz.models import tabulated_distribution
from binny.surveys.config_utils import list_configs, load_config
from binny.tomography.builders import build_tomography_from_spec
from binny.tomography.core import Tomography
from binny.tomography.specs import _parse_entry
from binny.utils.normalization import normalize_1d


def load_survey_config(survey: str) -> dict[str, Any]:
    """Load a built-in survey configuration by survey name.

    Args:
        survey: Survey preset name, such as ``"lsst"``, ``"desi"``, or
            ``"roman"``.

    Returns:
        Parsed survey configuration dictionary.
    """
    name = str(survey).strip().lower()
    return dict(load_config(f"{name}_survey_specs.yaml"))


def list_survey_configs() -> list[str]:
    """List built-in survey configuration names."""
    surveys = []

    for filename in list_configs():
        if filename.endswith("_survey_specs.yaml"):
            surveys.append(filename.removesuffix("_survey_specs.yaml"))

    return sorted(set(surveys))


def list_surveys() -> list[str]:
    """List available built-in surveys.

    Returns:
        Sorted survey names accepted by the survey preset API.
    """
    return list_survey_configs()


def list_survey_presets(survey: str) -> list[dict[str, Any]]:
    """List available tomography presets for a built-in survey.

    Args:
        survey: Survey name returned by ``list_surveys``.

    Returns:
        Preset descriptions and available selection arguments.
        Fields not specified in the configuration are omitted.
    """
    cfg = load_survey_config(survey)
    fields = ("name", "role", "year", "scenario", "sample", "kind")

    return [
        {key: entry[key] for key in fields if key in entry}
        for entry in cu._iter_tomography_entries(cfg)
    ]


def show_survey_config(
    survey: str,
    *,
    print_output: bool = True,
) -> str:
    """Show a built-in survey configuration as YAML text.

    Args:
        survey: Survey preset name, such as ``"lsst"``, ``"desi"``, or
            ``"roman"``.
        print_output: Whether to print the YAML text before returning it.

    Returns:
        The selected survey configuration formatted as YAML.
    """
    cfg = load_survey_config(survey)
    text = yaml.safe_dump(cfg, sort_keys=False)

    if print_output:
        print(text)

    return text


def build_survey_tomography(
    survey: str | None = None,
    *,
    config_file: str | Path | None = None,
    cfg: Mapping[Any, Any] | None = None,
    z: Any | None = None,
    tail_tolerance: float | None = None,
    role: str | None = None,
    year: Any | None = None,
    scenario: Any | None = None,
    sample: Any | None = None,
    overrides: Mapping[str, Any] | None = None,
    include_survey_metadata: bool = False,
    include_tomo_metadata: bool = False,
    include_photoz_diagnostics: bool = False,
) -> Tomography:
    """Build tomography from a survey preset or configuration.

    Args:
        survey: Built-in survey name, such as ``"lsst"`` or ``"desi"``.
        config_file: Path to a custom YAML file or shipped configuration.
        cfg: Optional in-memory survey configuration.
        z: Optional redshift grid overriding the configured grid.
        tail_tolerance: Optional excluded upper-tail population fraction.
            Overrides the configured tolerance when supplied. Extends
            the configured grid without changing its original binning
            interval. Ignored when z is explicitly supplied or when
            using predefined tomography.
        role: Optional tomography role selector.
        year: Optional survey year selector.
        scenario: Optional scenario selector.
        sample: Optional sample selector.
        overrides: Optional tomography specification overrides. Nested
            mappings are merged one level deep.
        include_survey_metadata: Whether to attach survey metadata.
        include_tomo_metadata: Whether to include tomography metadata.
        include_photoz_diagnostics: Whether to include photo-z diagnostics.

    Returns:
        Tomography containing the parent redshift distribution, bins,
        resolved specification, and requested metadata.

    Raises:
        ValueError: If configuration sources or tomography selection are invalid.
        FileNotFoundError: If the requested configuration cannot be found.
    """
    if sum(value is not None for value in (survey, config_file, cfg)) != 1:
        raise ValueError("Provide exactly one of survey, config_file, or cfg.")

    if survey is not None:
        name = str(survey).strip().lower()
        config_file = f"{name}_survey_specs.yaml"

    resolved_key = "survey"

    if config_file is not None:
        cfg, resolved_key = cu._resolve_config_entry(config_file=config_file)

    cfg = cu._require_mapping(cfg, what="cfg")

    entry = cu._require_single(
        cu._select_entries(
            cu._iter_tomography_entries(cfg),
            role=role,
            year=year,
            scenario=scenario,
            sample=sample,
        ),
        what="tomography entry",
    )

    spec = dict(entry)

    if overrides:
        for key, value in overrides.items():
            if isinstance(value, Mapping) and isinstance(spec.get(key), Mapping):
                if key == "bins":
                    modes = {"edges", "scheme", "segments"}
                    old_modes = modes.intersection(spec[key])
                    new_modes = modes.intersection(value)

                    old_predefined = spec[key].get("scheme") == "predefined"
                    new_predefined = value.get("scheme") == "predefined"

                    if new_modes and (new_modes != old_modes or old_predefined != new_predefined):
                        spec[key] = dict(value)
                        continue

                spec[key] = {**spec[key], **value}
            else:
                spec[key] = value

    original_predefined = entry.get("bins", {}).get("scheme") == "predefined"
    custom_binning = original_predefined and spec.get("bins", {}).get("scheme") != "predefined"

    if (
        spec.get("bins", {}).get("scheme") == "predefined"
        and overrides
        and overrides.get("nz") is not None
    ):
        raise ValueError("An explicit parent nz override requires custom binning.")

    parent = None
    parent_bin_weights = spec.pop("parent_bin_weights", None)

    if parent_bin_weights is not None:
        if not custom_binning:
            raise ValueError("parent_bin_weights requires custom binning of predefined tomography.")
        if spec.get("nz") is not None:
            raise ValueError(
                "Provide either parent_bin_weights or an explicit parent nz, not both."
            )

    if custom_binning:
        if spec.get("kind") not in {"deterministic", "specz", "photoz"}:
            raise ValueError(
                "Custom binning of predefined tomography requires "
                "kind='deterministic', kind='specz', or kind='photoz'."
            )

        if spec.get("nz") is None:
            original = _parse_entry(entry)

            if parent_bin_weights is not None:
                original["bins"]["bin_weights"] = parent_bin_weights

            if original["bins"].get("bin_weights") is None:
                raise ValueError(
                    "Custom binning requires population weights or "
                    "an explicitly supplied parent nz."
                )

            parent = build_tomography_from_spec(
                tomo_spec=original,
            )

            spec["nz"] = {
                "model": "tabulated",
                "z_input": parent.z.tolist(),
                "nz_input": normalize_1d(parent.z, parent.nz).tolist(),
            }

    if custom_binning:
        properties = dict(spec.get("sample_properties") or {})

        if parent is not None:
            original_provenance = (
                properties.get("parent_distribution", {}) if parent_bin_weights is None else {}
            )
            properties["parent_distribution"] = {
                **original_provenance,
                "definition": "weighted_released_bins",
                "weight_source": (
                    "user_supplied" if parent_bin_weights is not None else "survey_preset"
                ),
                "bin_weights": dict(original["bins"]["bin_weights"]),
            }
        else:
            properties["parent_distribution"] = {
                "definition": "user_supplied_model",
            }

        spec["sample_properties"] = properties

    spec = _parse_entry(spec)

    if spec["kind"] == "predefined":
        z_arr = None
        nz_arr = None
    elif parent is not None:
        z_arr = parent.z.copy() if z is None else np.asarray(z, dtype=np.float64)

        nz_arr = tabulated_distribution(
            z_arr,
            parent.z,
            parent.nz,
            normalize=True,
        )
    else:
        z_arr = cu._extract_z_grid(cfg, z)

        if z is None:
            tolerance = tail_tolerance

            if tolerance is None:
                grid_spec = cfg.get("z_grid") or {}
                tolerance = grid_spec.get("tail_tolerance")

            if tolerance is not None:
                entries = []

                for candidate in cu._iter_tomography_entries(cfg):
                    parsed = spec if candidate is entry else _parse_entry(candidate)

                    if parsed["kind"] != "predefined":
                        entries.append(parsed)

                original_range = (float(z_arr[0]), float(z_arr[-1]))

                extended = cu._extend_z_grid(
                    z_arr,
                    entries,
                    tail_tolerance=tolerance,
                )

                if extended.size > z_arr.size:
                    bins = spec["bins"]

                    if (
                        "scheme" in bins
                        and "range" not in bins
                        and spec["uncertainties"].get("z_ph") is None
                    ):
                        bins["range"] = original_range

                    z_arr = extended

        nz_arr = cu._build_parent_nz(spec, z_arr)

    result = build_tomography_from_spec(
        z=z_arr,
        nz=nz_arr,
        tomo_spec=spec,
        include_tomo_metadata=include_tomo_metadata,
        include_photoz_diagnostics=include_photoz_diagnostics,
    )

    if include_survey_metadata:
        result.survey_metadata = cu._survey_meta(
            cfg=cfg,
            resolved_key=resolved_key,
            role=spec["role"],
            year=spec["year"],
            scenario=spec["scenario"],
            sample=spec["sample"],
        )

    return result


def _aggregate_tabulated_population(
    tomography: Tomography,
    density: Mapping[str, Any],
) -> tuple[dict[int, float], dict[int, float]]:
    """Aggregate tabulated counts and volumes over aligned redshift bins.

    Args:
        tomography: Tomography defining the requested redshift intervals.
        density: Tabulated number-density column specification.

    Returns:
        Per-bin galaxy counts and comoving volumes in (Mpc/h)^3.

    Raises:
        ValueError: If the table is invalid or requested boundaries do not
            align with the native redshift intervals.
    """
    inputs = tomography.metadata.get("inputs", {})

    if (
        inputs.get("method") != "specz"
        or inputs.get("bin_edges_space") != "truez"
        or inputs.get("selection_kind") != "probability"
        or inputs.get("response_matrix_provided", False)
        or inputs.get("params")
    ):
        raise ValueError(
            "Tabulated population statistics require unmodified spectroscopic selection."
        )

    source = tomography.spec["nz"]["source"]
    table = cu._load_tabulated_source_table(source)

    if table.ndim != 2 or table.shape[0] == 0 or not np.all(np.isfinite(table)):
        raise ValueError("Invalid tabulated population data.")

    columns = {}

    for name in (
        "z_lower_col",
        "z_upper_col",
        "total_count_col",
        "volume_col",
        "n_gal_comoving_h3_mpc3_col",
    ):
        index = density.get(name)

        if (
            isinstance(index, bool)
            or not isinstance(index, (int, np.integer))
            or not 0 <= index < table.shape[1]
        ):
            raise ValueError(f"Invalid tabulated population column: {name}.")

        columns[name] = table[:, index]

    lo = columns["z_lower_col"]
    hi = columns["z_upper_col"]
    counts = columns["total_count_col"]
    volumes = columns["volume_col"]
    densities = columns["n_gal_comoving_h3_mpc3_col"]

    if (
        not np.all(hi > lo)
        or not np.all(np.diff(lo) > 0.0)
        or not np.allclose(hi[:-1], lo[1:], rtol=0.0, atol=1e-10)
    ):
        raise ValueError("Tabulated redshift intervals must be ordered and contiguous.")

    if np.any(counts < 0.0) or np.any(volumes <= 0.0):
        raise ValueError("Tabulated counts and volumes are physically invalid.")

    if np.any(densities < 0.0):
        raise ValueError("Tabulated comoving densities must be non-negative.")

    if not np.allclose(densities, counts / volumes, rtol=1e-6, atol=0.0):
        raise ValueError("Tabulated comoving densities disagree with counts divided by volume.")

    edges = tomography.metadata["bins"].get("bin_edges")

    if edges is None:
        raise ValueError("Tabulated densities require explicit tomography bin edges.")

    edges = np.asarray(edges, dtype=float)

    if (
        edges.ndim != 1
        or edges.size != len(tomography.bins) + 1
        or not np.all(np.isfinite(edges))
        or not np.all(np.diff(edges) > 0.0)
    ):
        raise ValueError("Invalid tomography bin edges.")

    if set(tomography.bins) != set(range(edges.size - 1)):
        raise ValueError("Tomography bin indices do not match redshift intervals.")

    native_edges = np.concatenate((lo, hi[-1:]))
    positions = []

    for edge in edges:
        matches = np.flatnonzero(np.isclose(native_edges, edge, rtol=0.0, atol=1e-10))

        if matches.size != 1:
            raise ValueError(
                f"Tomography edge {edge} does not align with tabulated redshift boundaries."
            )

        positions.append(int(matches[0]))

    if not np.all(np.diff(positions) > 0):
        raise ValueError("Requested intervals must contain distinct native bins.")

    counts_per_bin = {}
    volumes_per_bin = {}

    for i, (start, stop) in enumerate(zip(positions[:-1], positions[1:], strict=True)):
        counts_per_bin[i] = float(np.sum(counts[start:stop]))
        volumes_per_bin[i] = float(np.sum(volumes[start:stop]))

    return counts_per_bin, volumes_per_bin


def survey_population_stats(
    tomography: Tomography,
    *,
    fraction_mode: str | None = None,
    survey_area_arcmin2: float | None = None,
    decimal_places: int | None = None,
) -> dict[str, Any]:
    """Compute population statistics using survey number-density specifications.

    Args:
        tomography: Survey tomography containing population metadata.
        fraction_mode: Population convention, either "parent" or "selected".
            Must be explicit when angular density is supplied unless recorded
            in the survey number-density specification.
        survey_area_arcmin2: Optional survey area in square arcminutes.
        decimal_places: Optional rounding precision. None preserves full precision.

    Returns:
        Population fractions and available number densities and counts.

    Raises:
        ValueError: If required metadata is missing or the density
            specification cannot be resolved.
    """
    if not tomography.metadata:
        raise ValueError("Survey population statistics require tomography metadata.")

    properties = (tomography.spec or {}).get("sample_properties", {})
    density = properties.get("number_density") or {}

    if fraction_mode is None:
        fraction_mode = density.get("fraction_mode")

    counts = None
    volumes = None

    if density.get("model") == "tabulated_comoving":
        counts, volumes = _aggregate_tabulated_population(tomography, density)

    comoving = density.get("n_gal_comoving_h3_mpc3")

    if isinstance(comoving, (list, tuple)):
        reference_edges = density.get("bin_edges")
        actual_edges = tomography.metadata["bins"].get("bin_edges")

        if reference_edges is None or actual_edges is None:
            raise ValueError(
                "Per-bin comoving densities require reference and tomography bin edges."
            )

        reference_edges = np.asarray(reference_edges, dtype=float)
        actual_edges = np.asarray(actual_edges, dtype=float)

        if (
            reference_edges.ndim != 1
            or reference_edges.size != len(comoving) + 1
            or not np.all(np.isfinite(reference_edges))
            or not np.all(np.diff(reference_edges) > 0.0)
        ):
            raise ValueError("Invalid reference edges for per-bin comoving densities.")

        if reference_edges.shape != actual_edges.shape or not np.allclose(
            reference_edges, actual_edges, rtol=0.0, atol=1e-10
        ):
            raise ValueError(
                "Tomography bin edges do not match the per-bin density reference edges."
            )

        if set(tomography.bins) != set(range(len(comoving))):
            raise ValueError("Tomography bin indices do not match per-bin densities.")

        comoving = dict(enumerate(comoving))

    return population_stats(
        tomography.bins,
        tomography.metadata,
        angular_density_total=density.get("n_gal_arcmin2"),
        comoving_density=comoving,
        total_count_per_bin=counts,
        volume_per_bin=volumes,
        survey_area_arcmin2=survey_area_arcmin2,
        fraction_mode=fraction_mode,
        decimal_places=decimal_places,
    )
