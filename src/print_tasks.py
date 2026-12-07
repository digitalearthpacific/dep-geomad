from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
import json
from pathlib import Path
import re
import sys
import threading
from typing import Annotated, Optional

import boto3
import geopandas as gpd
import pandas as pd
import typer
from dep_tools.aws import get_s3_bucket_region, object_exists
from dep_tools.grids import PACIFIC_EPSG, PACIFIC_GRID_10, get_tiles, grid
from dep_tools.namers import S3ItemPath
from dep_tools.utils import bbox_across_180
from odc.geo import Geometry
from pystac_client import Client as StacClient

_CACHED_TILES_FILE = Path(__file__).parent / "all_tiles_300km.json"

# Catalog and collection settings per base product, matching run_task.py
STAC_SETTINGS = {
    "s2": {
        "catalog": "https://earth-search.aws.element84.com/v1",
        "collections": ["sentinel-2-l2a"],
    },
    "s1": {
        "catalog": "https://planetarycomputer.microsoft.com/api/stac/v1/",
        "collections": ["sentinel-1-rtc"],
    },
}

_STAC_CLIENTS = threading.local()


def _parse_years(years: str) -> list[str]:
    parts = years.split("-")
    if len(parts) == 1:
        return [f"{parts[0]}--P1Y"]
    if len(parts) == 2:
        return [f"{y}--P1Y" for y in range(int(parts[0]), int(parts[1]) + 1)]
    raise ValueError(f"{years} is not a valid value for --years")


def get_tiles_for_countries(country_codes, buffer_distance=None, resolution=30):
    """Fetch tiles for specific countries, downloading only their GADM data."""
    geometries = pd.concat(
        [
            gpd.read_file(
                f"https://geodata.ucdavis.edu/gadm/gadm4.1/gpkg/gadm41_{code}.gpkg",
                layer="ADM_ADM_0",
            )
            for code in country_codes
        ]
    )

    gridspec = grid(resolution=resolution)
    geo_dict = geometries.to_crs(PACIFIC_EPSG).simplify(0.1).to_frame().to_geo_dict()
    geometry = Geometry(geo_dict, crs=PACIFIC_EPSG).buffer(
        buffer_distance if buffer_distance is not None else 0.0
    )
    return gridspec.tiles_from_geopolygon(geopolygon=geometry)


def _load_cached_tiles():
    """Load pre-computed ALL/300km tile indices from JSON."""
    with open(_CACHED_TILES_FILE) as f:
        data = json.load(f)

    indices = []
    for col_str, encoded_rows in data.items():
        col = int(col_str)
        for item in encoded_rows:
            if isinstance(item, list):
                indices.extend((col, row) for row in range(item[0], item[1] + 1))
            else:
                indices.append((col, item))

    return [
        ((col, row), PACIFIC_GRID_10.tile_geobox((col, row))) for col, row in indices
    ]


def _load_tiles(regions: str, tile_buffer_kms: float):
    country_codes = None if regions.upper() == "ALL" else regions.split(",")
    if country_codes is None and tile_buffer_kms == 300:
        return _load_cached_tiles()
    if country_codes is not None:
        return get_tiles_for_countries(
            country_codes, buffer_distance=tile_buffer_kms * 1000
        )
    return get_tiles(country_codes=None, buffer_distance=tile_buffer_kms * 1000)


def _get_stac_client(catalog: str) -> StacClient:
    clients = getattr(_STAC_CLIENTS, "clients", None)
    if clients is None:
        clients = {}
        _STAC_CLIENTS.clients = clients
    if catalog not in clients:
        clients[catalog] = StacClient.open(catalog)
    return clients[catalog]


def _has_stac_data(tile_index, year, base_product, use_collection_one=False):
    """Fast check for data existence using max_items=1."""
    if base_product not in STAC_SETTINGS:
        return True

    settings = STAC_SETTINGS[base_product]
    collections = (
        ["sentinel-2-c1-l2a"]
        if base_product == "s2" and use_collection_one
        else settings["collections"]
    )

    geobox = PACIFIC_GRID_10.tile_geobox(tile_index)
    bbox = bbox_across_180(geobox)
    bboxes = bbox if isinstance(bbox, tuple) else (bbox,)
    client = _get_stac_client(settings["catalog"])
    stac_datetime = str(year).removesuffix("--P1Y")
    search_kwargs = dict(collections=collections, datetime=stac_datetime, max_items=1)
    return any(
        len(list(client.search(bbox=b, **search_kwargs).items())) > 0 for b in bboxes
    )


def _filter_concurrent(items, predicate, max_workers: int, limit: int | None = None):
    """Filter `items` concurrently, preserving order and stopping early at `limit`."""
    kept = set()
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(predicate, item): idx for idx, item in enumerate(items)
        }
        for future in as_completed(futures):
            if future.result():
                kept.add(futures[future])
                if limit is not None and len(kept) >= limit:
                    for pending in futures:
                        pending.cancel()
                    break
    return [items[idx] for idx in sorted(kept)]


def _filter_non_existing_tasks(
    tasks, output_bucket, base_product, version, output_prefix, full_path_prefix, limit
):
    """Return tasks whose output does not yet exist in S3, using concurrent HEAD requests."""
    thread_local = threading.local()

    def _is_missing(task):
        if not hasattr(thread_local, "client"):
            thread_local.client = boto3.client("s3")
        itempath = S3ItemPath(
            bucket=output_bucket,
            sensor=base_product,
            dataset_id="geomad",
            version=version,
            time=str(task["year"]),
            full_path_prefix=full_path_prefix,
        )
        stac_path = itempath.stac_path(re.split(r"[,_]", task["tile-id"]))
        if output_prefix is not None:
            stac_path = f"{output_prefix}/{stac_path}"
        return not object_exists(output_bucket, stac_path, client=thread_local.client)

    return _filter_concurrent(tasks, _is_missing, max_workers=50, limit=limit)


def _filter_stac(tasks, base_product, limit, use_collection_one=False):
    """Filter tasks by STAC data existence, concurrently with early termination."""
    return _filter_concurrent(
        tasks,
        lambda task: _has_stac_data(
            tuple(int(i) for i in re.split(r"[,_]", task["tile-id"])),
            task["year"],
            base_product,
            use_collection_one,
        ),
        max_workers=20,
        limit=limit,
    )


def main(
    years: Annotated[str, typer.Option()],
    version: Annotated[str, typer.Option()],
    regions: Optional[str] = "ALL",
    tile_buffer_kms: float = 0.0,
    limit: Optional[str] = None,
    base_product: str = "s2",
    output_bucket: Annotated[
        Optional[str], typer.Option("--output-bucket", "--bucket")
    ] = None,
    output_prefix: Optional[str] = None,
    overwrite: Annotated[bool, typer.Option()] = False,
    check_stac: Annotated[
        bool,
        typer.Option(
            help="Check STAC API for data existence before adding a tile to the task list."
        ),
    ] = False,
    use_collection_one: Annotated[bool, typer.Option()] = False,
) -> None:
    year_list = _parse_years(years)
    task_limit = int(limit) if limit is not None else None
    tiles = _load_tiles(regions, tile_buffer_kms)

    tasks = [
        {
            "tile-id": ",".join(str(i) for i in tile[0]),
            "year": year,
            "version": version,
        }
        for tile, year in product(list(tiles), year_list)
    ]

    if not overwrite and output_bucket is not None:
        aws_region = get_s3_bucket_region(output_bucket)
        full_path_prefix = f"https://{output_bucket}.s3.{aws_region}.amazonaws.com/"
        # Only early-stop S3 checks when we won't filter further by STAC data
        s3_limit = None if check_stac else task_limit
        tasks = _filter_non_existing_tasks(
            tasks,
            output_bucket,
            base_product,
            version,
            output_prefix,
            full_path_prefix,
            s3_limit,
        )

    if check_stac:
        tasks = _filter_stac(
            tasks, base_product, task_limit, use_collection_one=use_collection_one
        )

    if task_limit is not None:
        tasks = tasks[:task_limit]

    json.dump(tasks, sys.stdout)


if __name__ == "__main__":
    typer.run(main)
