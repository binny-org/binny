"""Survey configurations, tomography presets, and sky-area utilities."""

from binny.surveys.des import download_des_data
from binny.surveys.desi import download_desi_nz
from binny.surveys.euclid import download_euclid_data
from binny.surveys.hsc import download_hsc_data
from binny.surveys.kids import download_kids_data
from binny.surveys.sky import (
    arcmin2_to_deg2,
    arcmin2_to_sr,
    area_to_arcmin2,
    deg2_to_arcmin2,
    deg2_to_f_sky,
    deg2_to_sr,
    density_arcmin2_to_sr,
    density_sr_to_arcmin2,
    density_to_per_arcmin2,
    f_sky_to_deg2,
    f_sky_to_sr,
    sr_to_arcmin2,
    sr_to_deg2,
    sr_to_f_sky,
)
from binny.surveys.survey_presets import (
    build_survey_tomography,
    list_survey_configs,
    list_survey_presets,
    list_surveys,
    load_survey_config,
    show_survey_config,
    survey_population_stats,
)

__all__ = [
    "download_des_data",
    "download_desi_nz",
    "download_euclid_data",
    "download_hsc_data",
    "download_kids_data",
    "arcmin2_to_deg2",
    "arcmin2_to_sr",
    "area_to_arcmin2",
    "deg2_to_arcmin2",
    "deg2_to_f_sky",
    "deg2_to_sr",
    "density_arcmin2_to_sr",
    "density_sr_to_arcmin2",
    "density_to_per_arcmin2",
    "f_sky_to_deg2",
    "f_sky_to_sr",
    "sr_to_arcmin2",
    "sr_to_deg2",
    "sr_to_f_sky",
    "build_survey_tomography",
    "list_survey_configs",
    "list_survey_presets",
    "list_surveys",
    "load_survey_config",
    "show_survey_config",
    "survey_population_stats",
]
