"""STAC asset and item metadata definitions for GeoMAD products."""

# Sentinel-2 L2A spectral bands (ESA MSI / STAC EO extension v1.1.0).
# Columns: (asset_key, title, esa_name, common_name, center_wavelength_um, fwhm_um)
_S2_BAND_SPECS = (
    ("coastal", "Coastal aerosol (B01)", "B01", "coastal", 0.443, 0.027),
    ("blue", "Blue (B02)", "B02", "blue", 0.490, 0.098),
    ("green", "Green (B03)", "B03", "green", 0.560, 0.045),
    ("red", "Red (B04)", "B04", "red", 0.665, 0.038),
    ("rededge1", "Red edge 1 (B05)", "B05", "rededge", 0.704, 0.019),
    ("rededge2", "Red edge 2 (B06)", "B06", "rededge", 0.740, 0.018),
    ("rededge3", "Red edge 3 (B07)", "B07", "rededge", 0.783, 0.028),
    ("nir", "NIR (B08)", "B08", "nir", 0.842, 0.145),
    ("nir08", "Narrow NIR (B8A)", "B8A", "nir08", 0.865, 0.033),
    ("nir09", "Water vapour (B09)", "B09", "nir09", 0.945, 0.026),
    ("swir16", "SWIR 1.6 µm (B11)", "B11", "swir16", 1.610, 0.143),
    ("swir22", "SWIR 2.2 µm (B12)", "B12", "swir22", 2.190, 0.242),
)

S2_ASSET_METADATA: dict[str, dict] = {
    key: {
        "title": title,
        "extra_fields": {
            "eo:bands": [
                {
                    "name": name,
                    "common_name": common_name,
                    "center_wavelength": wavelength,
                    "full_width_half_max": fwhm,
                }
            ]
        },
    }
    for key, title, name, common_name, wavelength, fwhm in _S2_BAND_SPECS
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
        overrides.update({k: dict(v) for k, v in S2_ASSET_METADATA.items()})
    if visual:
        overrides["visual"] = {"roles": ["visual"], "title": "True colour image"}
    return overrides
