"""Generate survey presets from released HSC redshift distributions."""

import argparse
from pathlib import Path

import yaml

from binny.surveys.sky import deg2_to_f_sky

SAMPLES = {
    ("y1", "source"): "HSC Y1",
    ("y3", "source"): "HSC Y3",
    ("y3", "lens"): "HSC Y3 SDSS-BOSS",
}

RELEASE_URLS = {
    "y1": ("https://sci.nao.ac.jp/MEMBER/hamana/HSC16aCSTPCFbugfix/"),
    "y3": ("https://hsc-release.mtk.nao.ac.jp/doc/index.php/s19a-shape-catalog-pdr3/"),
}

PRODUCT_URLS = {
    "y1": ("https://sci.nao.ac.jp/MEMBER/hamana/HSC16aCSTPCFbugfix/hsc16a_cstpcf_h2020_bugfix.pz"),
    "y3": (
        "https://raw.githubusercontent.com/ztq1996/hscy3-data-sharing/"
        "885d5ccaf7444704c4463ce9f2f9c74e9be64048/"
        "3x2pt/hscy3_3x2_b0.fits"
    ),
}

REFERENCES = {
    ("y1", "source"): {
        "authors": "Hamana et al.",
        "arxiv": "1906.06041",
    },
    ("y3", "source"): {
        "authors": "Li et al.",
        "arxiv": "2304.00702",
    },
    ("y3", "lens"): {
        "authors": "Zhang et al.",
        "arxiv": "2507.01386",
    },
}

CALIBRATIONS = {
    ("y1", "source"): "COSMOS reweighting",
    ("y3", "source"): "Photometric and clustering redshift calibration",
    ("y3", "lens"): "Spectroscopic redshift histograms",
}

SOURCE_SELECTION_EDGES = [0.3, 0.6, 0.9, 1.2, 1.5]

SOURCE_FOOTPRINTS = {
    "y1": 136.9,
    "y3": 416.97,
}

SOURCE_NUMBER_DENSITIES = {
    "y1": [6.1, 6.1, 4.6, 2.7],
    "y3": [3.77, 5.07, 4.00, 2.12],
}

PHOTOZ_ESTIMATORS = {
    "y1": "Ephor AB",
    "y3": "DNNz",
}

LENS_SELECTION = {
    "labels": ["LOWZ", "CMASS1", "CMASS2"],
    "intervals": [
        [0.15, 0.35],
        [0.43, 0.55],
        [0.55, 0.70],
    ],
    "coordinate": "spectroscopic redshift",
    "absolute_magnitude": {
        "coordinate": "M_i - 5 log10(h)",
        "upper_limits": [-21.5, -21.9, -22.2],
    },
}


def _observational_properties(release, role, metadata):
    """Return published observational properties."""
    reference = REFERENCES[release, role]
    n_bins = metadata["n_bins"]

    if role == "source":
        area = SOURCE_FOOTPRINTS[release]
        f_sky = float(deg2_to_f_sky(area))
        densities = SOURCE_NUMBER_DENSITIES[release]

        if len(densities) != n_bins:
            raise ValueError(f"Invalid source densities for {release}.")

        if len(SOURCE_SELECTION_EDGES) != n_bins + 1:
            raise ValueError(f"Invalid selection edges for {release}.")

        properties = {
            "survey_area_deg2": area,
            "f_sky": f_sky,
            "analysis_footprint": {
                "survey_area_deg2": area,
                "f_sky": f_sky,
                "reference": reference,
            },
            "selection": {
                "edges": SOURCE_SELECTION_EDGES,
                "coordinate": "photometric redshift",
                "photoz_estimator": PHOTOZ_ESTIMATORS[release],
                "reference": reference,
            },
            "published_shape_statistics": {
                "sample": "tomographic_sources",
                "number_density": {
                    "unit": "arcmin^-2",
                    "definition": "effective",
                    "per_bin": densities,
                    "total": round(sum(densities), 2),
                },
                "reference": reference,
            },
        }

        if release == "y3":
            properties["published_shape_statistics"]["effective_shear_dispersion"] = {
                "convention": "per_component",
                "total": 0.236,
            }

        return properties

    if len(LENS_SELECTION["intervals"]) != n_bins:
        raise ValueError("Invalid HSC lens selection intervals.")

    return {
        "selection": {
            **LENS_SELECTION,
            "reference": reference,
        },
        "comoving_number_density": {
            "unit": "h^3 Mpc^-3",
            "per_bin": [1.8e-4, 7.4e-5, 4.5e-5],
            "approximate": True,
            "reference": reference,
        },
    }


def build_hsc_presets(data_dir: Path) -> dict:
    """Build HSC presets from extracted distributions and metadata."""
    entries = []

    for (release, role), sample in SAMPLES.items():
        path = data_dir / release / f"nz_{role}.txt"

        if not path.is_file():
            raise FileNotFoundError(path)

        metadata = yaml.safe_load(path.with_suffix(".yaml").read_text())

        if metadata["release"] != release or metadata["role"] != role:
            raise ValueError(f"Inconsistent sample metadata for {path}.")

        n_bins = metadata["n_bins"]

        provenance = {
            "collaboration": "HSC Collaboration",
            "release_url": RELEASE_URLS[release],
            "archive_url": PRODUCT_URLS[release],
            "redistribution_status": "unverified",
            "source_file": metadata["source_file"],
            "source_file_sha256": metadata["source_file_sha256"],
        }

        if "extension" in metadata:
            provenance["extension"] = metadata["extension"]

        if release == "y3" and role == "source":
            provenance["cross_validation"] = {
                "project": "CosmoSIS Standard Library",
                "repository": ("https://github.com/joezuntz/cosmosis-standard-library"),
                "repository_commit": ("a51c641cbd028f6d71629bd4072d2d0f6c6901c7"),
                "source_file": ("likelihood/hsc_cosmic_shear/hsc_y3_fourier_shear.sacc"),
                "source_file_sha256": (
                    "a28f9e2e088e92d96d2d87083a6eeeac4c0c84c6b48e033bd3d1dc1bf0d8958f"
                ),
                "comparison": "identical_redshift_grids_and_distributions",
            }

        properties = {
            "release": release,
            "sample": sample,
            "redshift_distribution": {
                "coordinate": "true_redshift",
                "definition": "released tomographic redshift distribution",
                "calibration": CALIBRATIONS[release, role],
                "native_coordinate": metadata["redshift_coordinate"],
                "native_normalization": metadata["native_normalization"],
                "normalization": metadata["normalization"],
                "reference": REFERENCES[release, role],
            },
            "provenance": provenance,
        }

        properties.update(_observational_properties(release, role, metadata))

        bins = {
            "scheme": "predefined",
            "source": {
                "path": f"hsc/{release}/{path.name}",
                "z_col": "z_mid",
                "bin_cols": {i: f"bin{i + 1}" for i in range(n_bins)},
            },
            "n_bins": n_bins,
            "normalize_bins": True,
            "norm_method": "trapezoid",
        }

        if role == "lens":
            counts = metadata["NGAL"]

            if len(counts) != n_bins:
                raise ValueError("Invalid HSC lens galaxy counts.")

            if any(count <= 0 or not float(count).is_integer() for count in counts):
                raise ValueError("Expected positive integer galaxy counts.")

            counts = [int(count) for count in counts]

            properties["galaxy_counts"] = {
                "per_bin": counts,
                "source": "FITS NGAL headers",
                "sample": "tomographic_lenses",
            }

            properties["total_galaxy_count"] = sum(counts)
            bins["bin_weights"] = dict(enumerate(counts))

            properties["parent_distribution"] = {
                "definition": "galaxy_count_weighted_mixture",
                "population_weights_available": True,
                "interpretation": (
                    "Count-weighted reconstruction of the released "
                    "spectroscopic lens distributions."
                ),
            }

        else:
            properties["parent_distribution"] = {
                "definition": "sum_of_released_bins",
                "population_weights_available": False,
                "interpretation": (
                    "Sum of the original released tomographic distributions, "
                    "not a calibrated population parent."
                ),
            }

        entries.append(
            {
                "name": sample,
                "role": role,
                "year": release,
                "kind": "predefined",
                "sample_properties": properties,
                "bins": bins,
            }
        )

    return {
        "name": "hsc",
        "survey_meta": {
            "description": (
                "Released HSC Y1 and Y3 source redshift distributions "
                "and HSC Y3 SDSS-BOSS spectroscopic lens distributions."
            ),
            "collaboration": "HSC Collaboration",
            "redistribution_status": "unverified",
            "analysis": {
                "y3_cosmic_shear_fourier": {
                    "year": "y3",
                    "observables": ["cosmic_shear"],
                    "multipole_ranges": {
                        "cosmic_shear": {
                            "min": 300,
                            "max": 1800,
                        },
                    },
                    "reference": {
                        "authors": "Dalal et al.",
                        "arxiv": "2304.00701",
                    },
                },
                "y3_3x2pt": {
                    "year": "y3",
                    "observables": [
                        "galaxy_clustering",
                        "galaxy_galaxy_lensing",
                        "cosmic_shear",
                    ],
                    "angular_scale_cuts": {
                        "xi_plus": {
                            "unit": "arcmin",
                            "min": 7.1,
                            "max": 56.6,
                        },
                        "xi_minus": {
                            "unit": "arcmin",
                            "min": 31.2,
                            "max": 248.0,
                        },
                    },
                    "physical_scale_cuts": {
                        "galaxy_galaxy_lensing": {
                            "unit": "h^-1 Mpc",
                            "min": 2.0,
                            "max": 70.0,
                        },
                    },
                    "bin_numbering": "one_based",
                    "excluded_correlation_pairs": {
                        "galaxy_galaxy_lensing": {
                            "ordering": ["lens", "source"],
                            "pairs": [[1, 1], [2, 1]],
                        },
                    },
                    "reference": {
                        "authors": "Zhang et al.",
                        "arxiv": "2507.01386",
                    },
                },
            },
        },
        "tomography": entries,
    }


def main():
    """Generate the HSC survey configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    cfg = build_hsc_presets(args.data_dir)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(cfg, sort_keys=False)
    args.output.write_text(text.replace("\n- name:", "\n\n- name:"))

    print(f"Generated {len(cfg['tomography'])} HSC presets.")
    print(args.output)


if __name__ == "__main__":
    main()
