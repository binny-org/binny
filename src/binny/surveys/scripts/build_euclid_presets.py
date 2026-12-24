"""Generate Euclid simulation benchmark survey presets."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

_RELEASES = {
    "dr1_like": "Euclid DR1-like",
    "dr3_like": "Euclid DR3-like",
}


def _build_entry(
    data_dir: Path,
    release: str,
    role: str = "source",
) -> dict[str, Any]:
    """Construct a predefined tomography specification."""
    metadata = yaml.safe_load((data_dir / release / "nz_source.yaml").read_text())

    bin_columns = [name for name in metadata["columns"] if name.startswith("bin")]

    provenance = {
        key: value
        for key, value in metadata.items()
        if key
        in {
            "doi",
            "license",
            "license_url",
            "source_file",
            "source_file_sha256",
            "archive_file",
            "archive_file_sha256",
            "archive_member",
            "nuisance_source_file",
            "nuisance_source_file_sha256",
            "extension",
        }
    }

    properties = {
        "release": release,
        "sample": _RELEASES[release],
        "data_kind": "simulation_benchmark",
        "observational": False,
        "selection_coordinate": "photometric_redshift",
        "provenance": provenance,
        "redshift_distribution": {
            "definition": "published CLOE simulation benchmark distribution",
            "native_coordinate": metadata["redshift_coordinate"],
            "native_normalization": metadata["native_normalization"],
            "normalization": metadata["normalization"],
        },
    }

    bins = {
        "scheme": "predefined",
        "source": {
            "path": f"euclid/{release}/nz_source.txt",
            "z_col": "z_mid",
            "bin_cols": dict(enumerate(bin_columns)),
        },
        "n_bins": len(bin_columns),
        "normalize_bins": True,
        "norm_method": "trapezoid",
    }

    if release == "dr3_like":
        nuisance = metadata["published_nuisance_parameters"]
        densities = metadata["number_density_arcmin2"]

        reference = {
            "authors": "Euclid Collaboration, Cardone et al.",
            "arxiv": "2510.09118",
        }

        properties["redshift_distribution"]["reference"] = reference
        properties["redshift_distribution"]["coordinate"] = "true_redshift"

        properties["number_density"] = {
            "unit": "arcmin^-2",
            "definition": "published_galaxy_surface_density",
            "fraction_mode": "parent",
            "per_bin": densities,
            "total": sum(densities),
            "n_gal_arcmin2": sum(densities),
        }

        properties["published_nuisance_parameters"] = nuisance

        properties["galaxy_bias"] = {
            "values": [row[nuisance["columns"].index("galaxy_bias")] for row in nuisance["values"]],
        }

        properties["selection"] = {
            "scheme": "equipopulated",
            "coordinate": "photometric_redshift",
            "range": [0.2, 2.5],
            "magnitude_limit": {
                "band": "I_E",
                "value": 24.5,
            },
            "reference": reference,
        }

        properties["parent_distribution"] = {
            "definition": "population_weighted_mixture",
            "population_weights_available": True,
            "weight_source": "published_galaxy_surface_densities",
        }

        bins["bin_weights"] = dict(enumerate(densities))

    else:
        properties["redshift_distribution"].update(
            {
                "redshift_grid_convention": metadata["redshift_grid_convention"],
                "released_mean_redshifts": metadata["released_mean_redshifts"],
                "stored_bin_sums": metadata["stored_bin_sums"],
            }
        )

        properties["parent_distribution"] = {
            "definition": "sum_of_released_bins",
            "population_weights_available": False,
            "interpretation": (
                "Sum of the released histogram values, not a calibrated population parent."
            ),
        }

    return {
        "name": _RELEASES[release],
        "role": role,
        "year": release,
        "kind": "predefined",
        "sample_properties": properties,
        "bins": bins,
    }


def build_euclid_presets(
    config: dict[str, Any],
    data_dir: Path,
) -> dict[str, Any]:
    """Add simulation benchmarks to the existing Euclid forecast presets."""
    config["survey_meta"]["description"] = (
        "Euclid nominal analytical forecast and CLOE simulation benchmark configurations."
    )

    config["tomography"] = [
        entry for entry in config["tomography"] if entry.get("year") not in _RELEASES
    ]

    config["tomography"].extend(
        [
            _build_entry(data_dir, "dr1_like"),
            _build_entry(data_dir, "dr3_like"),
            _build_entry(data_dir, "dr3_like", role="lens"),
        ]
    )

    return config


def main():
    """Generate Euclid survey specifications."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    config = yaml.safe_load(args.output.read_text())
    config = build_euclid_presets(config, args.data_dir)

    args.output.write_text(
        yaml.safe_dump(config, sort_keys=False),
        encoding="utf-8",
    )

    print(f"Generated {len(config['tomography'])} Euclid presets.")
    print(args.output)


if __name__ == "__main__":
    main()
