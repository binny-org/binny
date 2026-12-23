"""Generate survey presets from official DESI DR1 tables."""

from pathlib import Path

import numpy as np
import yaml

SURVEYS = Path(__file__).resolve().parents[1]
DATA = SURVEYS / "data"
CATALOGUE = DATA / "desi" / "dr1" / "v1.5"

SAMPLES = {
    "BGS_ANY": "bgs_any",
    "BGS_BRIGHT": "bgs_bright",
    "BGS_BRIGHT-21.5": "bgs_bright_21p5",
    "ELG_LOPnotqso": "elg",
    "LRG": "lrg",
    "QSO": "qso",
}


def main():
    """Generate the DESI survey configuration."""
    entries = []
    full_sky_deg2 = 4.0 * np.pi * (180.0 / np.pi) ** 2

    for tracer, sample in SAMPLES.items():
        for region in ("NGC", "SGC"):
            path = CATALOGUE / f"{tracer}_{region}_nz.txt"

            lines = path.read_text().splitlines()
            table = np.loadtxt(path)

            area = float(lines[0].removeprefix("#area is").split("square")[0])
            effective_area = float(lines[1].removeprefix("#effective area is").split("square")[0])

            entries.append(
                {
                    "role": "lens",
                    "sample": f"{sample}_{region.lower()}",
                    "name": f"DESI DR1 {tracer} {region}",
                    "kind": "specz",
                    "sample_properties": {
                        "release": "dr1",
                        "catalogue_version": "v1.5",
                        "tracer": tracer,
                        "region": region,
                        "survey_area_deg2": area,
                        "effective_area_deg2": effective_area,
                        "f_sky": float(area / full_sky_deg2),
                        "f_sky_effective": float(effective_area / full_sky_deg2),
                        "total_weighted_count": float(np.sum(table[:, 4])),
                        "total_volume_mpc3_hminus3": float(np.sum(table[:, 5])),
                        "mean_comoving_density_h3_mpc3": float(
                            np.sum(table[:, 4]) / np.sum(table[:, 5])
                        ),
                        "weighted_angular_density_deg2": float(np.sum(table[:, 4]) / area),
                        "weighted_angular_density_arcmin2": float(
                            np.sum(table[:, 4]) / (area * 3600.0)
                        ),
                        "number_density": {
                            "model": "tabulated_comoving",
                            "z_lower_col": 1,
                            "z_upper_col": 2,
                            "n_gal_comoving_h3_mpc3_col": 3,
                            "volume_col": 5,
                            "total_count_col": 4,
                        },
                    },
                    "nz": {
                        "model": "tabulated",
                        "source": {
                            "path": path.relative_to(DATA).as_posix(),
                            "z_col": 0,
                            "nz_col": 4,
                        },
                        "params": {"normalize": True},
                    },
                    "bins": {
                        "edges": [
                            float(table[0, 1]),
                            float(table[-1, 2]),
                        ],
                    },
                    "normalize_bins": True,
                }
            )

    z_max = max(entry["bins"]["edges"][-1] for entry in entries)

    cfg = {
        "name": "desi",
        "survey_meta": {
            "description": "Official DESI DR1 LSS redshift distributions.",
            "release": "dr1",
            "catalogue_version": "v1.5",
            "license": "CC BY 4.0",
        },
        "z_grid": {
            "start": 0.0,
            "stop": z_max,
            "n": int(np.ceil(z_max / 0.002)) + 1,
        },
        "tomography": entries,
    }

    output = SURVEYS / "configs" / "desi_survey_specs.yaml"
    text = yaml.safe_dump(cfg, sort_keys=False)
    text = text.replace("\n- role:", "\n\n- role:")
    output.write_text(text)

    print(f"Generated {len(entries)} DESI presets.")


if __name__ == "__main__":
    main()
