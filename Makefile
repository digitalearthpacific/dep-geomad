# Same Dask memory settings as the Argo workflow (dep-flux): no spill, pause or kill
export DASK_DISTRIBUTED__WORKER__MEMORY__TARGET = False
export DASK_DISTRIBUTED__WORKER__MEMORY__SPILL = False
export DASK_DISTRIBUTED__WORKER__MEMORY__PAUSE = False
export DASK_DISTRIBUTED__WORKER__MEMORY__TERMINATE = False

run-one-s2:
	python src/run_task.py \
		--tile-id=68,18 \
		--datetime=2024 \
		--version=0.0.1 \
		--output-bucket=dep-public-staging \
		--base-product="s2" \
		--decimated \
		--no-all-bands \
		--memory-limit 10GB \
		--overwrite
