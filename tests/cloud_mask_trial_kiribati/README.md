# Cloud mask trial: Kiribati (bright coral atolls, 10 m)

Stress-testing the redesigned vectorized asymmetric IRLS harmonic **`tmask`**
against the **`new`** SCL candidate (`medium+high` cloud with
`opening(3)->closing(3)->dilation(3)`, unioned with `scl == 1` unmorphed) at
**native 10 m resolution** on two bright coral atoll sites in Kiribati
(`1201×1201` px = `12×12 km` crops from `tests/test_regions.geojson`, 2025).
Nodata pixels are highlighted in **bright orange** (`#FFA500`).

While `tmask` was the runaway winner on dark, persistently cloudy volcanic
forest (`fiji_gao`), coral atolls test the opposite failure mode: **bright
white carbonate sandflats, shallow turquoise lagoons, and tidal variability**.

## Quantitative summary (native 10 m, 2025)

| Site | Config | Mask time (s) | Mean count | Median count | p05 count | Nodata (`count==0`) | Mean EMAD | p95 EMAD | Mean SMAD | p95 SMAD |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `kiribati_tarawa` (72 scenes) | **`new`** | 11.4 | **47.04** | **49.0** | **31.0** | **0.00%** | 362.6 | 1016.2 | 0.0023 | 0.0041 |
| `kiribati_tarawa` (72 scenes) | `tmask` | 44.0 | 35.33 | 42.0 | 7.0 | 0.00% | 265.8 | 615.4 | 0.0020 | 0.0034 |
| `kiribati_banana` (56 scenes) | **`new`** | 9.5 | **19.66** | **19.0** | **7.0** | 0.01% | 566.3 | 1281.4 | **0.0009** | **0.0022** |
| `kiribati_banana` (56 scenes) | `tmask` | 40.8 | 9.01 | 7.0 | 3.0 | 0.01% | 464.1 | 1024.6 | 0.0011 | 0.0030 |

## Kiribati — Tarawa (eastern lagoon, sandbars & Bonriki)

| `new` (SCL, orange = nodata) | `tmask` (IRLS harmonic, orange = nodata) |
|---|---|
| ![tarawa new](kiribati_tarawa_10m_new.png) | ![tarawa tmask](kiribati_tarawa_10m_tmask.png) |

![tarawa diagnostics](kiribati_tarawa_10m_diagnostics.png)

- **Nodata:** `0.00%` for both `new` and `tmask` (no orange holes).
- **What went wrong with `tmask`:** Along the bright intertidal sandbars,
  `tmask` anchored its dark 20th-percentile seed to **high-tide water** and
  then flagged sunny **low-tide exposed sand** (`green - green_hat > 400 DN`)
  as cloud — collapsing `count` from ~35–45 down to ~5–8 across the entire
  sandbar belt, artificially suppressing real tidal variability in `EMAD`, and
  introducing blotchy dark patches in the shallow lagoon.

## Kiribati — Banana / Kiritimati (bright carbonate flats & lagoons)

| `new` (SCL, orange = nodata) | `tmask` (IRLS harmonic, orange = nodata) |
|---|---|
| ![banana new](kiribati_banana_10m_new.png) | ![banana tmask](kiribati_banana_10m_tmask.png) |

![banana diagnostics](kiribati_banana_10m_diagnostics.png)

- **Nodata:** `0.01%` for both — `new` has two tiny orange patches on the
  brightest white salt/carbonate flats (where `SCL` flagged saturated crust);
  `tmask` scatters tiny orange specks along lagoon edges.
- **What went wrong with `tmask`:** Over bright lagoons and carbonate flats,
  the darkest 20% of dates are **cloud shadows and deeper-tide water**. Because
  `tmask` seeds from the darkest 20% and only masks bright positive outliers,
  it locks onto **cloud-shadowed observations as its "clear" baseline** and
  masks out real clear sunny scenes as "cloud" — cutting `mean_count` in half
  (`19.7 -> 9.0`, `median = 7.0`) and covering the lagoon and flats in dark
  blotchy shadow artifacts.

## Conclusion

Testing on Kiribati exposes the fundamental trade-off of lower-tail temporal
masking:
- Over **dark, stable tropical forest** (`fiji_gao`), seeding from the darkest
  20% isolates clear forest cleanly.
- Over **bright, tidally varying coral lagoons and carbonate flats**
  (`kiribati_tarawa`, `kiribati_banana`), the darkest 20% is **cloud shadow and
  high-tide water**, causing `tmask` to reject genuine clear sunny observations
  and lock in dark shadow blotches.

**`new` (SCL medium+high + `opening(3)->closing(3)->dilation(3)` | `scl==1`)
remains the best general-purpose mask for Pacific-wide GeoMAD 1.0.0** — it
performs reliably across both dark volcanic ridges and bright coral atolls
without bias toward cloud shadows or high tide.
