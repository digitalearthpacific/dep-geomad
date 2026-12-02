"""STAC asset and item metadata definitions for GeoMAD products."""

# Sentinel-2 L2A spectral band metadata (ESA MSI / STAC EO extension v1.1.0).
# Wavelengths are in micrometres.
S2_ASSET_METADATA: dict[str, dict] = {
    "coastal": {
        "title": "Coastal aerosol (B01)",
        "extra_fields": {
            "eo:bands": [
                {
                    "name": "B01",
                    "common_name": "coastal",
                    "center_wavelength": 0.443,
                    "full_width_half_max": 0.027,
                }
            ]
        },
    },
    "blue": {
        "title": "Blue (B02)",
        "extra_fields": {
            "eo:bands": [
                {
                    "name": "B02",
                    "common_name": "blue",
                    "center_wavelength": 0.490,
                    "full_width_half_max": 0.098,
                }
            ]
        },
    },
    "green": {
        "title": "Green (B03)",
        "extra_fields": {
            "eo:bands": [
                {
                    "name": "B03",
                    "common_name": "green",
                    "center_wavelength": 0.560,
                    "full_width_half_max": 0.045,
                }
            ]
        },
    },
    "red": {
        "title": "Red (B04)",
        "extra_fields": {
            "eo:bands": [
                {
                    "name": "B04",
                    "common_name": "red",
                    "center_wavelength": 0.665,
                    "full_width_half_max": 0.038,
                }
            ]
        },
    },
    "rededge1": {
        "title": "Red edge 1 (B05)",
        "extra_fields": {
            "eo:bands": [
                {
                    "name": "B05",
                    "common_name": "rededge",
                    "center_wavelength": 0.704,
                    "full_width_half_max": 0.019,
                }
            ]
        },
    },
    "rededge2": {
        "title": "Red edge 2 (B06)",
        "extra_fields": {
            "eo:bands": [
                {
                    "name": "B06",
                    "common_name": "rededge",
                    "center_wavelength": 0.740,
                    "full_width_half_max": 0.018,
                }
            ]
        },
    },
    "rededge3": {
        "title": "Red edge 3 (B07)",
        "extra_fields": {
            "eo:bands": [
                {
                    "name": "B07",
                    "common_name": "rededge",
                    "center_wavelength": 0.783,
                    "full_width_half_max": 0.028,
                }
            ]
        },
    },
    "nir": {
        "title": "NIR (B08)",
        "extra_fields": {
            "eo:bands": [
                {
                    "name": "B08",
                    "common_name": "nir",
                    "center_wavelength": 0.842,
                    "full_width_half_max": 0.145,
                }
            ]
        },
    },
    "nir08": {
        "title": "Narrow NIR (B8A)",
        "extra_fields": {
            "eo:bands": [
                {
                    "name": "B8A",
                    "common_name": "nir08",
                    "center_wavelength": 0.865,
                    "full_width_half_max": 0.033,
                }
            ]
        },
    },
    "nir09": {
        "title": "Water vapour (B09)",
        "extra_fields": {
            "eo:bands": [
                {
                    "name": "B09",
                    "common_name": "nir09",
                    "center_wavelength": 0.945,
                    "full_width_half_max": 0.026,
                }
            ]
        },
    },
    "swir16": {
        "title": "SWIR 1.6 µm (B11)",
        "extra_fields": {
            "eo:bands": [
                {
                    "name": "B11",
                    "common_name": "swir16",
                    "center_wavelength": 1.610,
                    "full_width_half_max": 0.143,
                }
            ]
        },
    },
    "swir22": {
        "title": "SWIR 2.2 µm (B12)",
        "extra_fields": {
            "eo:bands": [
                {
                    "name": "B12",
                    "common_name": "swir22",
                    "center_wavelength": 2.190,
                    "full_width_half_max": 0.242,
                }
            ]
        },
    },
}

COMMON_DERIVED_METADATA: dict[str, dict] = {
    "emad": {"title": "Euclidean median absolute deviation (EMAD)"},
    "smad": {"title": "Spectral median absolute deviation (SMAD)"},
    "bcmad": {"title": "Bray-Curtis median absolute deviation (BCMAD)"},
    "count": {"title": "Clear observation count"},
    "clear_fraction": {"title": "Clear observation fraction"},
}

SENSOR_COMMON_PROPERTIES: dict[str, dict] = {
    "s2": {"constellation": "sentinel-2", "instruments": ["msi"]},
    "s1": {"constellation": "sentinel-1", "instruments": ["c-sar"]},
}


def build_asset_overrides(base_product: str, visual: bool = False) -> dict[str, dict]:
    """Return per-asset STAC overrides (titles, roles, eo:bands) for a GeoMAD run."""
    overrides: dict[str, dict] = {
        k: dict(v) for k, v in COMMON_DERIVED_METADATA.items()
    }
    if base_product == "s2":
        for k, v in S2_ASSET_METADATA.items():
            overrides[k] = dict(v)
    if visual:
        overrides["visual"] = {"roles": ["visual"], "title": "True colour image"}
    return overrides
