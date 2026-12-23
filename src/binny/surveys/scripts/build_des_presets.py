"""Generate survey presets from released DES redshift distributions."""

import argparse
import math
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
    "ellipticity_dispersion": {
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


ANALYSIS_FOOTPRINTS = {
    "y1": {
        "survey_area_deg2": 1321.0,
        "reference": {"arxiv": "1708.01536"},
    },
    "y3": {
        "survey_area_deg2": 4143.17,
        "reference": {"arxiv": "2105.13546"},
    },
    "y6": Y6_FOOTPRINT,
}

LENS_COUNTS = {
    "y1": {
        "per_bin": [63719, 163446, 240727, 143524, 42275],
        "reference": {"arxiv": "1708.01536"},
    },
    "y3": {
        "per_bin": [
            2236473,
            1599500,
            1627413,
            2175184,
            1583686,
            1494250,
        ],
        "reference": {
            "doi": "10.1093/mnras/stad2945",
            "table": 1,
        },
    },
    "y6": {
        "per_bin": [
            1852538,
            1335294,
            1413738,
            1783834,
            1391521,
            1409280,
        ],
        "reference": {"arxiv": "2601.14484"},
    },
}

SOURCE_COUNTS = {
    "y3": {
        "total": 100204026,
        "reference": {"arxiv": "2105.13546"},
    },
    "y6": {
        "total": 139662173,
        "reference": {"arxiv": "2510.23566", "table": 1},
    },
}

SOURCE_TOMOGRAPHIC_STATISTICS = {
    "y1": {
        "number_density": {
            "unit": "arcmin^-2",
            "definition": "effective",
            "heymans2012": [1.52, 1.55, 1.63, 0.83],
            "chang2013": [1.47, 1.46, 1.50, 0.73],
        },
        "ellipticity_dispersion": {
            "convention": "per_component",
            "heymans2012": [0.26, 0.29, 0.27, 0.29],
            "chang2013": [0.25, 0.28, 0.26, 0.27],
        },
        "reference": {"arxiv": "1708.01538", "table": 1},
    },
    "y3": {
        "galaxy_counts": [
            24940465,
            25280405,
            24891859,
            25091297,
        ],
        "number_density": {
            "unit": "arcmin^-2",
            "definition": "effective",
            "per_bin": [1.476, 1.479, 1.484, 1.461],
            "total": 5.590,
        },
        "ellipticity_dispersion": {
            "convention": "per_component",
            "per_bin": [0.243, 0.262, 0.259, 0.301],
            "total": 0.268,
        },
        "reference": {"arxiv": "2105.13543", "table": 1},
    },
    "y6": {
        "galaxy_counts": [
            33707071,
            34580888,
            34646416,
            36727798,
        ],
        "number_density": {
            "unit": "arcmin^-2",
            "definition": "effective",
            "per_bin": [2.05, 2.10, 2.14, 2.32],
            "total": 8.29,
        },
        "ellipticity_dispersion": {
            "convention": "per_component",
            "per_bin": [0.265, 0.287, 0.282, 0.347],
            "total": 0.289,
        },
        "shear_response": {
            "per_bin": [0.856, 0.869, 0.819, 0.692],
            "total": 0.819,
        },
        "reference": {
            "doi": "10.1103/c87p-j9nt",
            "journal": "Phys. Rev. D 113, 103503 (2026)",
            "table": 2,
        },
    },
}

SOURCE_NOISE = {
    "y1": {
        "number_density": {
            "unit": "arcmin^-2",
            "definition": "effective",
            "heymans2012": 5.50,
            "chang2013": 5.14,
        },
        "ellipticity_dispersion": {
            "convention": "per_component",
            "heymans2012": 0.275,
            "chang2013": 0.266,
        },
        "reference": {"arxiv": "1708.01538", "table": 1},
    },
    "y3": {
        "number_density": {
            "unit": "arcmin^-2",
            "definition": "effective",
            "heymans2012": 5.59,
            "chang2013": 5.32,
        },
        "ellipticity_dispersion": {
            "convention": "per_component",
            "heymans2012": 0.261,
            "chang2013": 0.255,
        },
        "reference": {"arxiv": "2501.05665", "table": 3},
    },
}

SELECTION = {
    "y1": {
        "lens": {
            "edges": [0.15, 0.30, 0.45, 0.60, 0.75, 0.90],
            "coordinate": "redMaGiC estimated redshift",
            "reference": {"arxiv": "1708.01536"},
        },
        "source": {
            "edges": [0.20, 0.43, 0.63, 0.90, 1.30],
            "coordinate": "photometric redshift",
            "reference": {"arxiv": "1708.01538"},
        },
    },
    "y3": {
        "lens": {
            "edges": [0.20, 0.40, 0.55, 0.70, 0.85, 0.95, 1.05],
            "coordinate": "DNF estimated redshift",
            "reference": {"doi": "10.1093/mnras/stad2945"},
        },
    },
    "y6": Y6_SELECTION,
}


def _sky_fraction(area_deg2: float) -> float:
    """Return the fraction of the full sky covered by an area."""
    return area_deg2 / (4.0 * math.pi * (180.0 / math.pi) ** 2)


def _observational_properties(release: str, role: str) -> dict:
    """Return published DES sample properties and derived quantities."""
    footprint = dict(ANALYSIS_FOOTPRINTS[release])
    area = footprint["survey_area_deg2"]

    footprint["f_sky"] = _sky_fraction(area)

    properties = {
        "survey_area_deg2": area,
        "f_sky": footprint["f_sky"],
        "analysis_footprint": footprint,
    }

    selection = SELECTION.get(release, {}).get(role)
    if selection is not None:
        properties["selection"] = selection

    if role == "lens":
        counts = LENS_COUNTS[release]["per_bin"]
        total = sum(counts)

        properties["galaxy_counts"] = LENS_COUNTS[release]
        properties["total_galaxy_count"] = total
        properties["angular_density_deg2"] = total / area
        properties["angular_density_arcmin2"] = total / (area * 3600.0)
        properties["angular_density_per_bin_arcmin2"] = [
            count / (area * 3600.0) for count in counts
        ]

    elif release in SOURCE_COUNTS:
        counts = SOURCE_COUNTS[release]
        total = counts["total"]

        properties["galaxy_counts"] = counts
        properties["total_galaxy_count"] = total
        properties["angular_density_deg2"] = total / area
        properties["angular_density_arcmin2"] = total / (area * 3600.0)

    if role == "source" and release in SOURCE_NOISE:
        properties["published_shape_statistics"] = SOURCE_NOISE[release]

    if role == "source":
        properties["published_tomographic_statistics"] = SOURCE_TOMOGRAPHIC_STATISTICS[release]

    return properties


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

            properties.update(_observational_properties(release, role))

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
                properties["released_ellipticity_dispersion"] = {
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

                if role == "source":
                    properties["catalogue_properties"] = {
                        **Y6_CATALOGUE,
                        "f_sky": _sky_fraction(Y6_CATALOGUE["survey_area_deg2"]),
                    }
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
                    counts = LENS_COUNTS[release]["per_bin"]
                    bins["bin_weights"] = dict(enumerate(counts))

                    properties["parent_distribution"] = {
                        "definition": "count-weighted mixture",
                        "population_weights_available": True,
                        "population_weight_definition": "raw_galaxy_count",
                        "systematic_weight_sums_available": False,
                        "reference": LENS_COUNTS[release]["reference"],
                    }

                    properties["number_density"] = {
                        "n_gal_arcmin2": properties["angular_density_arcmin2"],
                        "definition": "raw_galaxy_count_per_area",
                        "fraction_mode": "parent",
                    }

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
