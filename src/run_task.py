from logging import INFO, Formatter, Logger, StreamHandler, getLogger

import boto3
import dask
import typer
from dask.distributed import Client
from dep_tools.aws import object_exists
from dep_tools.exceptions import EmptyCollectionError
from dep_tools.grids import PACIFIC_GRID_10, PACIFIC_GRID_30
from dep_tools.loaders import OdcLoader
from dep_tools.namers import S3ItemPath
from dep_tools.searchers import PystacSearcher
from dep_tools.stac_utils import StacCreator
from dep_tools.task import AwsStacTask as Task
from dep_tools.writers import AwsDsCogWriter
from odc.stac import configure_s3_access
from typing_extensions import Annotated
from utils import (
    GeoMADPostProcessor,
    GeoMADSentinel2Processor,
    GeoMADSentinel1Processor,
)
from planetary_computer import sign_url

S2_BANDS = [
    "scl",
    "coastal",
    "blue",
    "green",
    "red",
    "rededge1",
    "rededge2",
    "rededge3",
    "nir",
    "nir08",
    "nir09",
    "swir16",
    "swir22",
]

# Static processing extension fields for the Sentinel-2 product (written to
# every STAC Item as processing:<key>). {collection} is filled in at run time.
S2_PROCESSING = {
    "facility": "Digital Earth Pacific",
    "lineage": (
        "Geometric median and median absolute deviations (GeoMAD) of Sentinel-2 "
        "Level-2A surface reflectance from Element 84 Earth Search ({collection}). "
        "Pixels flagged by the scene classification (SCL) as saturated or "
        "defective, or as medium or high probability cloud, are masked before "
        "the composite is computed; the cloud mask is cleaned with morphological "
        "opening, closing and dilation (3 pixels)."
    ),
}

LANDSAT_BANDS = ["qa_pixel", "red", "green", "blue", "nir08", "swir16", "swir22"]


def get_logger(region_code: str) -> Logger:
    """Set up a simple logger"""
    console = StreamHandler()
    time_format = "%Y-%m-%d %H:%M:%S"
    console.setFormatter(
        Formatter(
            fmt=f"%(asctime)s %(levelname)s ({region_code}):  %(message)s",
            datefmt=time_format,
        )
    )

    log = getLogger("GEOMAD")
    log.addHandler(console)
    log.setLevel(INFO)
    return log


def main(
    tile_id: Annotated[str, typer.Option()],
    datetime: Annotated[str, typer.Option()],
    version: Annotated[str, typer.Option()],
    output_bucket: str = None,
    base_product: str = "ls",
    memory_limit: str = "50GB",
    n_workers: int = 2,
    threads_per_worker: int = 32,
    xy_chunk_size: int = 3201,
    load_chunk_size: Annotated[
        int | None,
        typer.Option(
            help=(
                "Spatial chunk size for loading. Larger chunks mean far fewer S3 "
                "reads. Defaults to --xy-chunk-size."
            )
        ),
    ] = None,
    geomad_threads: int = 10,
    decimated: bool = False,
    all_bands: Annotated[bool, typer.Option()] = True,
    overwrite: Annotated[bool, typer.Option()] = False,
    scale: Annotated[float | None, typer.Option()] = None,
    offset: Annotated[float | None, typer.Option()] = None,
    visual: Annotated[bool, typer.Option()] = True,
    public_url_prefix: Annotated[
        str | None,
        typer.Option(
            help=(
                "Base URL for asset and item hrefs, e.g. https://files.example.com/. "
                "Default (empty) uses https://<bucket>.s3.<region>.amazonaws.com/, "
                "which doesn't work for buckets with dots in their name."
            )
        ),
    ] = None,
    frisky: Annotated[
        bool,
        typer.Option(
            help=(
                "Run on the Frisky scheduler (getfrisky.dev). Telemetry can be "
                "inspected with `frisky observe overview <dashboard url>`."
            )
        ),
    ] = False,
    s2_old_filter: Annotated[bool, typer.Option()] = False,
    use_collection_one: Annotated[bool, typer.Option()] = False,
    only_tier_one: Annotated[bool, typer.Option()] = True,
    fall_back_to_tier_two: Annotated[bool, typer.Option()] = True,
) -> None:
    log = get_logger(tile_id)
    log.info("Starting processing.")

    if base_product in ["s1", "s2"]:
        log.info("Running at 10 m")
        grid = PACIFIC_GRID_10
    else:
        log.info("Running at 30 m")
        grid = PACIFIC_GRID_30

    load_chunk_size = load_chunk_size or xy_chunk_size

    tile_index = tuple(int(i) for i in tile_id.split(","))
    geobox = grid.tile_geobox(tile_index)

    if decimated:
        log.warning("Running at 1/10th resolution")
        geobox = geobox.zoom_out(10)

    # Make sure we can access S3
    log.info("Configuring S3 access")
    configure_s3_access(cloud_defaults=True)

    client = boto3.client("s3")

    itempath = S3ItemPath(
        bucket=output_bucket,
        sensor=base_product,
        dataset_id="geomad",
        version=version,
        time=datetime,
        # Empty string (e.g. an unset Argo parameter) means use the default
        full_path_prefix=(
            public_url_prefix.rstrip("/") + "/" if public_url_prefix else None
        ),
    )
    stac_document = itempath.stac_path(tile_id)

    # If we don't want to overwrite, and the destination file already exists, skip it
    if not overwrite and object_exists(output_bucket, stac_document, client=client):
        log.info(f"Item already exists at {stac_document}")
        # This is an exit with success
        raise typer.Exit()

    search_kwargs = {}
    processing = None
    load_kwargs = {}
    processor_args = {}
    drop_vars = []

    if base_product == "ls":
        raise Exception("Only S2 is supported at the moment")

        # bands = LANDSAT_BANDS
        # if not all_bands:
        #     bands = ["qa_pixel", "red", "green", "blue"]

        # loader = LandsatOdcLoader(
        #     **common_load_args,
        #     odc_load_kwargs=dict(
        #         fail_on_error=False,
        #         resolution=resolution,
        #         groupby="solar_day",
        #         bands=bands,
        #     ),
        #     exclude_platforms=["landsat-7"],
        #     only_tier_one=only_tier_one,
        #     fall_back_to_tier_two=fall_back_to_tier_two,
        # )
        # ProcessorClass = GeoMADLandsatProcessor
    elif base_product == "s2":
        log.info("Configuring Sentinel-2 process")

        if not all_bands:
            bands = ["scl", "red", "green", "blue"]
        else:
            bands = S2_BANDS

        load_kwargs = {"nodata": 0}

        catalog = "https://earth-search.aws.element84.com/v1/"

        collection = "sentinel-2-l2a"
        if use_collection_one:
            collection = "sentinel-2-c1-l2a"

        log.info(f"Using collection {collection}")
        processing = {
            k: v.format(collection=collection) for k, v in S2_PROCESSING.items()
        }

        ProcessorClass = GeoMADSentinel2Processor
        chunks = dict(time=1, x=load_chunk_size, y=load_chunk_size)
        drop_vars = ["scl"]
    elif base_product == "s1":
        log.info("Configuring Sentinel-1 process")

        bands = ["vv", "vh"]

        catalog = "https://planetarycomputer.microsoft.com/api/stac/v1/"
        collection = "sentinel-1-rtc"

        # Only use descending data
        query = {
            "sat:orbit_state": {"eq": "descending"},
            "sar:polarizations": {
                "eq": ["VV", "VH"]
            },  # Use only VV and VH polarizations
        }
        search_kwargs = {"query": query}

        # Planetary computer needs URL signing
        load_kwargs = {"patch_url": sign_url}

        ProcessorClass = GeoMADSentinel1Processor
        chunks = dict(time=1, x=load_chunk_size, y=load_chunk_size)
    else:
        raise Exception(f"Base product {base_product} not supported")

    searcher = PystacSearcher(
        catalog=catalog, collections=[collection], datetime=datetime, **search_kwargs
    )

    loader = OdcLoader(
        bands=bands,
        chunks=chunks,
        groupby="solar_day",
        fail_on_error=False,
        **load_kwargs,
    )

    geomad_options = dict(
        work_chunks=(xy_chunk_size, xy_chunk_size),
        num_threads=geomad_threads,
        maxiters=100,
    )

    if scale is not None:
        geomad_options["scale"] = scale

    if offset is not None:
        geomad_options["offset"] = offset

    processor = ProcessorClass(
        geomad_options=geomad_options,
        min_timesteps=5,
        drop_vars=drop_vars,
        **processor_args,
    )

    # Custom writer so we write multithreaded
    writer = AwsDsCogWriter(itempath, write_multithreaded=True)

    # A true colour image (uint8 RGBA, stretched 0-3000) is only made for S2
    visual = visual and base_product == "s2"
    asset_overrides = (
        {"visual": {"roles": ["visual"], "title": "True colour image"}}
        if visual
        else None
    )

    # STAC making thing
    stac_creator = StacCreator(
        itempath=itempath,
        with_raster=True,
        asset_overrides=asset_overrides,
        processing=processing,
    )

    post_processor = GeoMADPostProcessor(
        vars=bands,
        drop_vars=drop_vars,
        scale=scale,
        offset=offset,
        visual=visual,
    )

    try:
        # TODO: Shift dask config out to environment variables...
        with dask.config.set(
            {
                "dataframe.shuffle.method": "p2p",
                "distributed.worker.memory.target": False,
                "distributed.worker.memory.spill": False,
                # Never pause: an oversized tile should OOM fast and be retried
                # with more memory, not crawl one task at a time (Frisky pauses
                # against the container limit even with --memory-limit 0)
                "distributed.worker.memory.pause": False,
                "distributed.worker.memory.terminate": 0.98,
            }
        ):
            with Client(
                n_workers=n_workers,
                threads_per_worker=threads_per_worker,
                memory_limit=memory_limit,
            ) as client:
                if frisky:
                    from frisky import hijack

                    client = hijack(client)
                    log.info(f"Using Frisky, dashboard at {client.dashboard_link}")
                log.info(
                    (
                        f"Started dask client with {n_workers} workers "
                        f"and {threads_per_worker} threads with "
                        f"{memory_limit} memory"
                    )
                )
                paths = Task(
                    itempath=itempath,
                    id=tile_index,
                    area=geobox,
                    searcher=searcher,
                    loader=loader,
                    processor=processor,
                    writer=writer,
                    logger=log,
                    post_processor=post_processor,
                    stac_creator=stac_creator,
                    # Sets the start, end and centre datetimes of the STAC Item
                    period=datetime,
                ).run()
    except EmptyCollectionError:
        log.info("No items found for this tile")
        raise typer.Exit()  # Exit with success
    except Exception as e:
        log.exception(f"Failed to process with error: {e}")
        raise typer.Exit(code=1)

    log.info(
        f"Completed processing. Wrote {len(paths)} items to https://{output_bucket}.s3.us-west-2.amazonaws.com/{stac_document}"
    )


if __name__ == "__main__":
    typer.run(main)
