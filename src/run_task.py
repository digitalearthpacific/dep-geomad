from dataclasses import dataclass
from datetime import datetime as DateTime, timezone
import json
from logging import INFO, Formatter, Logger, LogRecord, StreamHandler, getLogger
import re

import boto3
import typer
from dask.distributed import Client
from dep_tools.aws import object_exists
from dep_tools.exceptions import EmptyCollectionError
from dep_tools.grids import PACIFIC_GRID_10
from dep_tools.loaders import OdcLoader
from dep_tools.namers import S3ItemPath
from dep_tools.searchers import PystacSearcher
from dep_tools.stac_utils import StacCreator
from dep_tools.task import AwsStacTask as Task
from dep_tools.writers import AwsDsCogWriter
from odc.stac import configure_rio
from planetary_computer import sign_url
from typing_extensions import Annotated

from stac_metadata import (
    S2_ASSET_METADATA,
    SENSOR_COMMON_PROPERTIES,
    build_asset_overrides,
)
from utils import (
    GeoMADPostProcessor,
    GeoMADProcessor,
    GeoMADSentinel1Processor,
    GeoMADSentinel2Processor,
    Sentinel2Loader,
)

S2_BANDS = ["scl", *S2_ASSET_METADATA]

# Static processing extension fields for Sentinel-2 ({collection} filled at run time).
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


class JsonFormatter(Formatter):
    """Format log records as single-line JSON objects."""

    def __init__(self, tile_id: str):
        super().__init__()
        self.tile_id = tile_id

    def format(self, record: LogRecord) -> str:
        entry = {
            "timestamp": DateTime.fromtimestamp(
                record.created, tz=timezone.utc
            ).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "tile_id": self.tile_id,
            # getMessage() stringifies non-str messages, e.g. the lists dep-tools logs
            "message": record.getMessage(),
        }
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def get_logger(region_code: str) -> Logger:
    """Set up a logger that emits one JSON object per line."""
    log = getLogger("GEOMAD")
    if not log.handlers:
        log.addHandler(StreamHandler())
    for handler in log.handlers:
        handler.setFormatter(JsonFormatter(tile_id=region_code))
    log.setLevel(INFO)
    log.propagate = False
    return log


def _parse_tile_id(tile_id: str) -> tuple[int, ...]:
    """Parse a comma- or underscore-separated tile ID into an integer tuple."""
    return tuple(int(i) for i in re.split(r"[,_]", tile_id))


def _normalize_period(datetime: str) -> str:
    """Normalize a bare 4-digit year (e.g. '2025') to odc-stats '2025--P1Y'."""
    if re.fullmatch(r"\d{4}", datetime):
        return f"{datetime}--P1Y"
    return datetime


@dataclass
class _ProductConfig:
    collection: str
    bands: list[str]
    drop_vars: list[str]
    searcher: PystacSearcher
    loader: OdcLoader
    processor_cls: type[GeoMADProcessor]
    processing: dict[str, str] | None


def _configure_product(
    base_product: str,
    datetime: str,
    xy_chunk_size: int,
    all_bands: bool,
    include_s2_jp2: bool,
    use_collection_one: bool,
    log: Logger,
) -> _ProductConfig:
    chunks = dict(time=1, x=xy_chunk_size, y=xy_chunk_size)

    if base_product == "s2":
        log.info("Configuring Sentinel-2 process")
        collection = "sentinel-2-c1-l2a" if use_collection_one else "sentinel-2-l2a"
        log.info(f"Using collection {collection}")
        bands = S2_BANDS if all_bands else ["scl", "red", "green", "blue"]
        return _ProductConfig(
            collection=collection,
            bands=bands,
            drop_vars=["scl"],
            searcher=PystacSearcher(
                catalog="https://earth-search.aws.element84.com/v1/",
                collections=[collection],
                datetime=datetime,
            ),
            loader=Sentinel2Loader(
                bands=bands,
                chunks=chunks,
                groupby="solar_day",
                fail_on_error=True,
                nodata=0,
                include_jp2=include_s2_jp2,
                log=log,
            ),
            processor_cls=GeoMADSentinel2Processor,
            processing={
                k: v.format(collection=collection) for k, v in S2_PROCESSING.items()
            },
        )

    if base_product == "s1":
        log.info("Configuring Sentinel-1 process")
        collection = "sentinel-1-rtc"
        bands = ["vv", "vh"]
        return _ProductConfig(
            collection=collection,
            bands=bands,
            drop_vars=[],
            searcher=PystacSearcher(
                catalog="https://planetarycomputer.microsoft.com/api/stac/v1/",
                collections=[collection],
                datetime=datetime,
                query={
                    "sat:orbit_state": {"eq": "descending"},
                    "sar:polarizations": {"eq": ["VV", "VH"]},
                },
            ),
            loader=OdcLoader(
                bands=bands,
                chunks=chunks,
                groupby="solar_day",
                fail_on_error=True,
                patch_url=sign_url,
            ),
            processor_cls=GeoMADSentinel1Processor,
            processing=None,
        )

    raise ValueError(f"Base product {base_product!r} not supported")


def _build_run_parameters(
    base_product: str,
    collection: str,
    processor: GeoMADProcessor,
    decimated: bool,
    all_bands: bool,
    visual: bool,
    scale: float | None,
    offset: float | None,
    include_s2_jp2: bool,
) -> dict:
    params: dict = {
        "base_product": base_product,
        "collection": collection,
        "min_timesteps": processor.min_timesteps,
        "decimated": decimated,
        "all_bands": all_bands,
        "visual": visual,
    }
    if scale is not None:
        params["scale"] = scale
    if offset is not None:
        params["offset"] = offset
    if base_product == "s2":
        params["include_s2_jp2"] = include_s2_jp2
        # Format ops as strings ("opening(3)") rather than mixed [str, int]
        # lists so Arrow / stac-geoparquet (rustac) can infer a homogeneous type.
        params["mask_filters"] = {
            ", ".join(k) if isinstance(k, tuple) else k: [
                f"{op}({radius})" for op, radius in v
            ]
            for k, v in processor.mask_filters.items()
        }
    return params


def main(
    tile_id: Annotated[str, typer.Option()],
    datetime: Annotated[str, typer.Option()],
    version: Annotated[str, typer.Option()],
    output_bucket: Annotated[str, typer.Option()],
    base_product: str = "s2",
    memory_limit: str = "50GB",
    n_workers: int = 2,
    threads_per_worker: int = 32,
    xy_chunk_size: int = 3201,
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
    include_s2_jp2: Annotated[
        bool,
        typer.Option(
            help=(
                "Use Sentinel-2 scenes that Earth Search only has as JP2s (e.g. "
                "MGRS squares 1KAV and 1KAA, on the antimeridian), with ESA's "
                "+1000 offset removed. They fill a strip that otherwise has no "
                "data, from few scenes. Turn off to leave them out."
            )
        ),
    ] = True,
    use_collection_one: Annotated[bool, typer.Option()] = False,
    subtiles: Annotated[
        int,
        typer.Option(
            help=(
                "Split Sentinel-2 tiles into N×N spatial sub-regions processed "
                "sequentially to bound peak memory (1 disables)."
            )
        ),
    ] = 3,
) -> None:
    log = get_logger(tile_id)
    log.info("Starting processing.")

    period = _normalize_period(datetime)

    product = _configure_product(
        base_product=base_product,
        datetime=period,
        xy_chunk_size=xy_chunk_size,
        all_bands=all_bands,
        include_s2_jp2=include_s2_jp2,
        use_collection_one=use_collection_one,
        log=log,
    )

    log.info("Running at 10 m")
    tile_index = _parse_tile_id(tile_id)
    geobox = PACIFIC_GRID_10.tile_geobox(tile_index)
    if decimated:
        log.warning("Running at 1/10th resolution")
        geobox = geobox.zoom_out(10)

    # Requester pays is needed for Earth Search's antimeridian JP2 scenes
    # (UTM zone 1 AV/AA in sentinel-s2-l2a). Use configure_rio (not
    # configure_s3_access) so boto3 refreshes STS/IRSA credentials automatically.
    log.info("Configuring S3 access")
    configure_rio(
        cloud_defaults=True,
        aws={"requester_pays": True},
        GDAL_HTTP_MAX_RETRY="10",
        GDAL_HTTP_RETRY_DELAY="2",
    )

    itempath = S3ItemPath(
        bucket=output_bucket,
        sensor=base_product,
        dataset_id="geomad",
        version=version,
        time=period,
        # Empty string (e.g. an unset Argo parameter) means use the default
        full_path_prefix=(
            public_url_prefix.rstrip("/") + "/" if public_url_prefix else None
        ),
    )
    stac_document = itempath.stac_path(tile_index)

    if not overwrite and object_exists(
        output_bucket, stac_document, client=boto3.client("s3")
    ):
        log.info(f"Item already exists at {stac_document}")
        raise typer.Exit()

    geomad_options: dict = dict(
        work_chunks=(xy_chunk_size, xy_chunk_size),
        num_threads=geomad_threads,
        maxiters=100,
    )
    if scale is not None:
        geomad_options["scale"] = scale
    if offset is not None:
        geomad_options["offset"] = offset

    processor_kwargs: dict = dict(
        geomad_options=geomad_options,
        min_timesteps=5,
        drop_vars=product.drop_vars,
    )
    if base_product == "s2":
        processor_kwargs["subtiles"] = (subtiles, subtiles)
        processor_kwargs["log"] = log
    processor = product.processor_cls(**processor_kwargs)
    writer = AwsDsCogWriter(
        itempath, write_multithreaded=True, compress="zstd", predictor=2
    )

    # True colour image (uint8 RGBA, stretched 0-3000) is only made for S2
    visual = visual and base_product == "s2"
    run_parameters = _build_run_parameters(
        base_product=base_product,
        collection=product.collection,
        processor=processor,
        decimated=decimated,
        all_bands=all_bands,
        visual=visual,
        scale=scale,
        offset=offset,
        include_s2_jp2=include_s2_jp2,
    )

    stac_creator = StacCreator(
        itempath=itempath,
        with_raster=True,
        asset_overrides=build_asset_overrides(base_product, visual=visual),
        processing=product.processing,
        parameters=run_parameters,
        thumbnail="visual" if visual else None,
    )
    post_processor = GeoMADPostProcessor(
        vars=product.bands,
        drop_vars=product.drop_vars,
        scale=scale,
        offset=offset,
        visual=visual,
        extra_stac_properties=SENSOR_COMMON_PROPERTIES.get(base_product),
    )

    try:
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
                f"Started dask client with {n_workers} workers "
                f"and {threads_per_worker} threads with {memory_limit} memory"
            )
            paths = Task(
                itempath=itempath,
                id=tile_index,
                area=geobox,
                searcher=product.searcher,
                loader=product.loader,
                processor=processor,
                writer=writer,
                logger=log,
                post_processor=post_processor,
                stac_creator=stac_creator,
                period=period,
            ).run()
    except EmptyCollectionError:
        log.info("No items found for this tile")
        raise typer.Exit()
    except Exception as e:
        log.exception(f"Failed to process with error: {e}")
        raise typer.Exit(code=1)

    output_url = (
        f"{public_url_prefix.rstrip('/')}/{stac_document}"
        if public_url_prefix
        else f"s3://{output_bucket}/{stac_document}"
    )
    log.info(f"Completed processing. Wrote {len(paths)} items to {output_url}")


if __name__ == "__main__":
    typer.run(main)
