"""Generate survey presets from released KiDS redshift distributions."""

import argparse
from pathlib import Path

import yaml

from binny.surveys.sky import deg2_to_f_sky

SAMPLES = {
    "450": "KiDS-450",
    "kv450": "KiDS+VIKING-450",
    "1000": "KiDS-1000",
    "1000_vdb22": "KiDS-1000 vdB22",
    "legacy": "KiDS-Legacy",
}

RELEASE_URL = "https://kids.strw.leidenuniv.nl/sciencedata.php"

ARCHIVE_DIRECTORIES = {
    "450": "cs2016",
    "kv450": "cs2018",
    "1000": "DR4/data_files",
    "1000_vdb22": "sci_data",
    "legacy": "sci_data",
}

REFERENCES = {
    "450": {"arxiv": "1606.05338"},
    "kv450": {"arxiv": "1812.06076"},
    "1000": {"arxiv": "2007.15635"},
    "1000_vdb22": {
        "arxiv": "2204.02396",
        "authors": "van den Busch et al.",
        "year": 2022,
    },
    "legacy": {
        "arxiv": "2503.19440",
        "journal": "A&A 703, A144 (2025)",
        "table": 3,
    },
}

SELECTION_EDGES = {
    "1000": [0.1, 0.3, 0.5, 0.7, 0.9, 1.2],
    "1000_vdb22": [0.1, 0.3, 0.5, 0.7, 0.9, 1.2],
    "legacy": [0.1, 0.42, 0.58, 0.71, 0.9, 1.14, 2.0],
}

ANALYSIS_FOOTPRINTS = {
    "1000": {
        "survey_area_deg2": 777.4,
        "reference": {"arxiv": "2007.15635"},
    },
    "legacy": {
        "survey_area_deg2": 967.4,
        "reference": {
            "arxiv": "2503.19440",
            "section": 2,
        },
    },
    "450": {
        "survey_area_deg2": 360.3,
        "reference": {
            "arxiv": "1606.05338",
            "url": "https://kids.strw.leidenuniv.nl/DR3/lensing.php",
        },
    },
    "kv450": {
        "survey_area_deg2": 341.3,
        "reference": {"arxiv": "1812.06076"},
    },
}

PUBLISHED_COUNTS = {
    "450": {
        "per_bin": [3879823, 2990099, 2970570, 2687130],
        "sample": "tomographic_sources",
        "full_catalogue_count": 14640774,
        "reference": {"arxiv": "1606.05338", "table": 1},
    },
    "kv450": {
        "per_bin": [1027504, 1798830, 3638808, 2640450, 2628350],
        "sample": "tomographic_sources",
        "reference": {"arxiv": "1812.06076", "table": 2},
    },
    "1000": {
        "per_bin": [
            1792136,
            3681319,
            6148102,
            4544395,
            5096059,
        ],
        "sample": "gold",
        "reference": {
            "arxiv": "2007.15635",
            "table": 1,
        },
    },
    "legacy": {
        "per_bin": [
            7416371,
            7359911,
            6799681,
            6880432,
            6477538,
            5960461,
        ],
        "sample": "gold",
        "reference": {
            "arxiv": "2503.19441",
            "table": 1,
            "sample": "final gold-selected sources",
        },
    },
}

PUBLISHED_SHAPE_STATISTICS = {
    "1000": {
        "sample": "gold",
        "number_density": {
            "unit": "arcmin^-2",
            "definition": "effective",
            "per_bin": [0.62, 1.18, 1.85, 1.26, 1.31],
            "total": 6.17,
            "reference_equation": "Joachimi et al. (2021), C.12",
        },
        "ellipticity_dispersion": {
            "convention": "per_component",
            "per_bin": [0.270, 0.258, 0.273, 0.254, 0.270],
            "total": 0.265,
        },
        "reference": {
            "arxiv": "2007.15635",
            "table": 1,
        },
    },
    "450": {
        "sample": "tomographic_sources",
        "number_density": {
            "unit": "arcmin^-2",
            "definition": "effective",
            "heymans2012": {
                "per_bin": [2.35, 1.86, 1.83, 1.49],
                "full_catalogue": 8.53,
            },
            "chang2013": {
                "per_bin": [1.94, 1.59, 1.52, 1.09],
                "full_catalogue": 6.85,
            },
        },
        "ellipticity_dispersion": {
            "convention": "per_component",
            "per_bin": [0.293, 0.287, 0.279, 0.288],
            "full_catalogue": 0.290,
            "weighted": True,
        },
        "reference": {"arxiv": "1606.05338", "table": 1},
    },
    "kv450": {
        "sample": "tomographic_sources",
        "number_density": {
            "unit": "arcmin^-2",
            "definition": "effective",
            "per_bin": [0.80, 1.33, 2.35, 1.55, 1.44],
            "total": 7.38,
            "reference_definition": "Heymans et al. (2012)",
        },
        "ellipticity_dispersion": {
            "convention": "per_component",
            "per_bin": [0.276, 0.269, 0.290, 0.281, 0.294],
            "total": 0.283,
        },
        "reference": {"arxiv": "1812.06076", "table": 2},
    },
    "legacy": {
        "sample": "gold",
        "number_density": {
            "unit": "arcmin^-2",
            "definition": "effective",
            "per_bin": [1.77, 1.65, 1.50, 1.46, 1.35, 1.07],
            "total": 8.79,
            "reference_equation": "Joachimi et al. (2021), C.12",
        },
        "ellipticity_dispersion": {
            "convention": "per_component",
            "per_bin": [0.28, 0.27, 0.29, 0.26, 0.28, 0.30],
            "total": 0.28,
            "reference_equation": "Joachimi et al. (2021), C.9",
            "multiplicative_shear_calibration": True,
        },
        "reference": {
            "arxiv": "2503.19441",
            "table": 1,
            "sample": "final gold-selected sources",
        },
    },
}


def _observational_properties(release, metadata):
    """Return published sample properties and derived quantities."""
    properties = {}

    if release in ANALYSIS_FOOTPRINTS:
        footprint = dict(ANALYSIS_FOOTPRINTS[release])
        area = footprint["survey_area_deg2"]
        footprint["f_sky"] = float(deg2_to_f_sky(area))

        properties.update(
            {
                "survey_area_deg2": area,
                "f_sky": footprint["f_sky"],
                "analysis_footprint": footprint,
            }
        )

    edges = metadata.get(
        "selection_edges",
        SELECTION_EDGES.get(release),
    )

    if edges is not None:
        if len(edges) != metadata["n_bins"] + 1:
            raise ValueError(f"Invalid selection edges for {release}.")

        properties["selection"] = {
            "edges": edges,
            "coordinate": "BPZ photometric redshift z_B",
            "reference": REFERENCES[release],
        }

    if release in PUBLISHED_COUNTS:
        counts = PUBLISHED_COUNTS[release]
        per_bin = counts["per_bin"]

        if len(per_bin) != metadata["n_bins"]:
            raise ValueError(f"Invalid galaxy counts for {release}.")

        properties["galaxy_counts"] = counts
        properties["total_galaxy_count"] = sum(per_bin)

        if "survey_area_deg2" in properties:
            area = properties["survey_area_deg2"]

            properties["angular_density_deg2"] = sum(per_bin) / area
            properties["angular_density_arcmin2"] = sum(per_bin) / (area * 3600.0)
            properties["angular_density_per_bin_arcmin2"] = [
                count / (area * 3600.0) for count in per_bin
            ]

    if release in PUBLISHED_SHAPE_STATISTICS:
        properties["published_shape_statistics"] = PUBLISHED_SHAPE_STATISTICS[release]

    return properties


def build_kids_presets(data_dir: Path) -> dict:
    """Build KiDS presets from extracted distributions and metadata."""
    entries = []

    for release, sample in SAMPLES.items():
        path = data_dir / release / "nz_source.txt"
        metadata = yaml.safe_load(path.with_suffix(".yaml").read_text())

        if not path.is_file():
            raise FileNotFoundError(path)

        n_bins = metadata["n_bins"]

        archive_url = (
            "https://kids.strw.leidenuniv.nl/"
            f"{ARCHIVE_DIRECTORIES[release]}/"
            f"{metadata['source_archive']}"
        )

        provenance = {
            "collaboration": "KiDS Collaboration",
            "release_url": RELEASE_URL,
            "archive_url": archive_url,
            "redistribution_status": "permitted_with_attribution",
            "license": "CC-BY-4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "license_source": "https://kids.strw.leidenuniv.nl/acknowledgements.php",
            "source_archive": metadata["source_archive"],
            "source_archive_sha256": metadata["source_archive_sha256"],
            "source_members": metadata["source_members"],
        }

        for key in ("source_member_sha256", "extension"):
            if key in metadata:
                provenance[key] = metadata[key]

        properties = {
            "release": release,
            "sample": sample,
            "redshift_distribution": {
                "coordinate": "true_redshift",
                "definition": "released calibrated tomographic distribution",
                "calibration": metadata["calibration"],
                "native_coordinate": metadata["redshift_coordinate"],
                "normalization": metadata["normalization"],
                "reference": REFERENCES[release],
            },
            "provenance": provenance,
        }

        properties.update(_observational_properties(release, metadata))

        bins = {
            "scheme": "predefined",
            "source": {
                "path": f"kids/{release}/{path.name}",
                "z_col": "z_mid",
                "bin_cols": {i: f"bin{i + 1}" for i in range(n_bins)},
            },
            "n_bins": n_bins,
            "normalize_bins": True,
            "norm_method": "trapezoid",
        }

        if "NGAL" in metadata:
            densities = metadata["NGAL"]

            if len(densities) != n_bins:
                raise ValueError(f"Invalid NGAL values for {release}.")

            properties["released_number_density"] = {
                "per_bin": densities,
                "sum_per_bin": sum(densities),
                "source": "FITS NGAL headers",
                "definition_status": "unverified",
            }

            bins["bin_weights"] = dict(enumerate(densities))

            properties["parent_distribution"] = {
                "definition": "NGAL-weighted mixture",
                "interpretation": (
                    "Relative FITS NGAL weights, not verified galaxy counts "
                    "or sums of shear weights."
                ),
            }

        else:
            properties["parent_distribution"] = {
                "definition": "sum_of_released_bins",
                "population_weights_available": False,
            }

        if "SIG_E" in metadata:
            properties["released_ellipticity_dispersion"] = {
                "per_bin": metadata["SIG_E"],
                "source": "FITS SIG_E headers",
                "definition_status": "unverified",
            }

        entries.append(
            {
                "name": sample,
                "role": "source",
                "year": release,
                "kind": "predefined",
                "sample_properties": properties,
                "bins": bins,
            }
        )

    return {
        "name": "kids",
        "survey_meta": {
            "description": (
                "Released KiDS-450, KV450, KiDS-1000, "
                "KiDS-1000 vdB22 and KiDS-Legacy calibrated "
                "tomographic redshift distributions."
            ),
            "collaboration": "KiDS Collaboration",
            "redistribution_status": "permitted_with_attribution",
            "license": "CC-BY-4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "license_source": "https://kids.strw.leidenuniv.nl/acknowledgements.php",
        },
        "tomography": entries,
    }


def main():
    """Generate the KiDS survey configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    cfg = build_kids_presets(args.data_dir)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(cfg, sort_keys=False)
    args.output.write_text(text.replace("\n- name:", "\n\n- name:"))

    print(f"Generated {len(cfg['tomography'])} KiDS presets.")
    print(args.output)


if __name__ == "__main__":
    main()
