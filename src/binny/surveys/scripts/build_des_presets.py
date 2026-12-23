"""Generate survey presets from released DES redshift distributions."""

import argparse
from pathlib import Path

import yaml

SAMPLES = {
    "y1": {"lens": "redMaGiC", "source": "Metacalibration"},
    "y3": {"lens": "MagLim", "source": "Metacalibration"},
    "y6": {"lens": "MagLim++", "source": "Metadetection"},
}

RELEASE_URLS = {
    "y1": "https://desdr-server.ncsa.illinois.edu/despublic/y1a1_files/",
    "y3": "https://desdr-server.ncsa.illinois.edu/despublic/y3a2_files/",
    "y6": "https://des.ncsa.illinois.edu/releases/y6a2/Y6key-products",
}

Y6_CATALOGUE = {
    "survey_area_deg2": 4422.0,
    "total_galaxy_count": 151922791,
    "number_density": {
        "unit": "arcmin^-2",
        "definition": "effective",
        "heymans2012": 8.22,
        "chang2013": 7.97,
    },
    "shape_noise": {
        "convention": "per_component",
        "heymans2012": 0.289,
        "chang2013": 0.270,
    },
    "reference": {
        "arxiv": "2501.05665",
        "table": 3,
        "equations": [11, 12, 13, 14],
    },
}

Y6_FOOTPRINT = {
    "survey_area_deg2": 4031.04,
    "definition": "joint_cosmology_footprint",
    "reference": {
        "arxiv": "2509.07943",
        "section": "3.4",
        "table": 2,
    },
}

Y6_SELECTION = {
    "lens": {
        "edges": [0.20, 0.40, 0.55, 0.70, 0.85, 0.95, 1.05],
        "coordinate": "DNF estimated redshift",
        "reference": {"arxiv": "2509.07964"},
    },
    "source": {
        "edges": [0.0, 0.40, 0.68, 0.96, 3.0],
        "coordinate": "SOM cell redshift mode",
        "reference": {"arxiv": "2510.23566"},
    },
}


def build_des_presets(data_dir: Path) -> dict:
    """Build DES presets from extracted redshift tables and metadata."""
    entries = []

    for release, samples in SAMPLES.items():
        for role, sample in samples.items():
            paths = sorted((data_dir / release).glob(f"*_nz_{role}.txt"))

            if len(paths) != 1:
                raise ValueError(
                    f"Expected one table for DES {release} {role}, found {len(paths)}."
                )

            path = paths[0]
            metadata = yaml.safe_load(path.with_suffix(".yaml").read_text())

            n_bins = metadata["n_bins"]

            properties = {
                "release": release,
                "sample": sample,
                "redshift_distribution": {
                    "coordinate": "true_redshift",
                    "definition": "released calibrated tomographic distribution",
                },
                "provenance": {
                    "collaboration": "DES Collaboration",
                    "release_url": RELEASE_URLS[release],
                    "redistribution_status": "unverified",
                    "source_file": metadata["source_file"],
                    "source_sha256": metadata["source_sha256"],
                    "extension": metadata["extension"],
                },
            }

            bins = {
                "scheme": "predefined",
                "source": {
                    "path": f"des/{release}/{path.name}",
                    "z_col": "z_mid",
                    "bin_cols": {i: f"bin{i + 1}" for i in range(n_bins)},
                },
                "n_bins": n_bins,
                "normalize_bins": True,
                "norm_method": "trapezoid",
            }

            if "number_density_per_bin" in metadata:
                densities = metadata["number_density_per_bin"]

                properties["released_number_density"] = {
                    "per_bin": densities,
                    "source": "FITS NGAL headers",
                    "definition_status": "unverified",
                }

                bins["bin_weights"] = dict(enumerate(densities))

                properties["parent_distribution"] = {
                    "definition": "NGAL-weighted mixture",
                    "interpretation": ("Relative FITS NGAL weights, not verified galaxy counts."),
                }
            else:
                properties["parent_distribution"] = {
                    "definition": "sum_of_released_bins",
                    "population_weights_available": False,
                }

            if "sigma_e_per_bin" in metadata:
                properties["released_shape_noise"] = {
                    "per_bin": metadata["sigma_e_per_bin"],
                    "source": "FITS SIG_E headers",
                    "definition_status": "unverified",
                }

            if role == "source" and release in {"y3", "y6"}:
                properties["parent_distribution"]["bin_conditionalization"] = True

            if release == "y6":
                properties["provenance"].update(
                    {
                        "distribution_source": "CosmoSIS standard library",
                        "distribution_release": (
                            "https://github.com/cosmosis-developers/"
                            "cosmosis-standard-library/pull/248"
                        ),
                    }
                )
                properties["analysis_footprint"] = Y6_FOOTPRINT
                properties["selection"] = Y6_SELECTION[role]

                if role == "source":
                    properties["catalogue_properties"] = Y6_CATALOGUE
                    properties["parent_distribution"].update(
                        {
                            "population_weight_definition": (
                                "sum_of_statistical_shear_weight_times_response"
                            ),
                            "directly_calibrated_parent_available": False,
                            "calibration_reference": {"arxiv": "2510.23566"},
                        }
                    )

                if role == "lens":
                    properties["fiducial_analysis"] = {
                        "excluded_bins": [2],
                        "bin_numbering": "DES one-based",
                    }

            entries.append(
                {
                    "name": f"DES {release.upper()} {sample}",
                    "role": role,
                    "year": release,
                    "kind": "predefined",
                    "sample_properties": properties,
                    "bins": bins,
                }
            )

    return {
        "name": "des",
        "survey_meta": {
            "description": (
                "Released DES Y1, Y3 and Y6 calibrated tomographic redshift distributions."
            ),
            "collaboration": "DES Collaboration",
            "redistribution_status": "unverified",
        },
        "tomography": entries,
    }


def main():
    """Generate the DES survey configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    cfg = build_des_presets(args.data_dir)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(cfg, sort_keys=False)
    args.output.write_text(text.replace("\n- name:", "\n\n- name:"))

    print(f"Generated {len(cfg['tomography'])} DES presets.")
    print(args.output)


if __name__ == "__main__":
    main()
