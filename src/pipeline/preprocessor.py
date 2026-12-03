# src/pipeline/preprocessor.py
"""Standardize, compute anomalies, coarsen, fit DataProcessor, build bundle."""

from pathlib import Path
from typing import Optional
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from time import perf_counter
import numpy as np
import pandas as pd
import xarray as xr

from deepsensor.data import DataProcessor, construct_circ_time_ds
from utils.coordinates import standardize_dates, standardize_coords
from utils.seasonal import SeasonalCycleProcessor

from pipeline.config import PipelineConfig


# -----------------------------------------------------------------------
# Fill value handling
# -----------------------------------------------------------------------
# Default sentinel/fill values applied when a source doesn't declare fill_values.
# Verified: all current sources encode land/fill as NaN or a meaningful 0.
# The former global -1 rule NaN'd 44 legitimate ERA5 values (t2m/u10/v10);
# -99999 matched nothing. Default is now NO replacement.
_DEFAULT_FILL_VALUES = []


def _resolve_fill_values(source_entry) -> list:
    """
    Determine which sentinel/fill values to NaN-out for a source.

    Semantics:
        fill_values is None -> _DEFAULT_FILL_VALUES (empty)
        fill_values == []   -> no replacement
        fill_values == [..] -> use exactly those
    """
    fv = getattr(source_entry, "fill_values", None)
    if fv is None:
        return list(_DEFAULT_FILL_VALUES)
    return list(fv)

# -----------------------------------------------------------------------
# Public entry point
# -----------------------------------------------------------------------

def preprocess_all(config: PipelineConfig, raw_datasets: dict) -> dict:
    """
    Full preprocessing pipeline. Returns a dict of processed products
    ready for task loading.

    Steps:
        1. Standardize coords and dates
        2. Apply per-source coarsening
        3. Compute anomalies (if requested)
        4. Extract lakemask for sampling (pre-DataProcessor)
        5. Fit DataProcessor (target first) and process all datasets
        6. Build temporal encodings + mask_time_ds
        7. Save processed outputs
        8. Return bundle dict

    Parameters
    ----------
    config : PipelineConfig
    raw_datasets : dict
        Output of data_loader.load_raw_datasets()

    Returns
    -------
    dict with keys like 'sst', 'sst_anom', 'bathy', 'lakemask', 'data_processor', etc.
    """
    processed_dir = Path(config.paths.processed_dir)
    dp_dir = Path(config.paths.data_processor_dir)

    # Check cache first
    if not config.preprocessing.force_reprocess and _cache_exists(processed_dir, dp_dir):
        print("Loading from processed cache...")
        return load_processed_cache(config)

    print("Running preprocessing pipeline...")

    # 1. Standardize coords and dates
    standardized = _standardize_all(raw_datasets, config)

    # 2. Apply per-source coarsening
    standardized = _coarsen_sources(standardized, config)

    # 3. Compute anomalies for any source with use_anomalies=True
    seasonal_processor = None
    for name, source in config.data_sources.items():
        if source.use_anomalies and name in standardized:
            print(f"\nNow computing anomalies for '{name}' (removing climatology)...")
            seasonal_dir = Path(config.paths.seasonal_dir)
            # anom_ds, seasonal_processor = _compute_anomalies(
            #     standardized[name],
            #     seasonal_dir,
            #     fit_intervals=config.training.train_range,
            #     name=name,
            # )
            pc = config.preprocessing
            anom_ds, seasonal_processor = _compute_anomalies(
                standardized[name],
                Path(config.paths.seasonal_dir),
                fit_intervals=config.preprocessing.fit_range,
                name=name,
                method=pc.climatology_method,
                n_harmonics=pc.n_harmonics,
                smooth_window=pc.smooth_window,
            )
            # Store anomalies alongside original
            anom_key = f"{name}_anom"
            standardized[anom_key] = anom_ds

    # 4. Extract lakemask for sampling (pre-DataProcessor, lat/lon coords)
    lakemask_sampling = _get_lakemask_sampling(standardized, config)

    # 5. Keep pre-DataProcessor versions for model.predict(X_t=...)
    pre_dp_datasets = {}
    for name, source in config.data_sources.items():
        roles = source.role if isinstance(source.role, list) else [source.role]
        if "target" in roles:
            pre_dp_datasets[f"{name}_stand"] = standardized[name].copy()
            anom_key = f"{name}_anom"
            if anom_key in standardized:
                pre_dp_datasets[f"{anom_key}_stand"] = standardized[anom_key].copy()

    # 6. Fit DataProcessor and process all datasets
    data_processor, processed = _fit_and_process(config, standardized)

    # 7. Build temporal features and mask_time_ds
    reference_ds = _get_reference_temporal_ds(processed, config)
    cosD, sinD = _make_time_features(reference_ds)
    mask_time_ds = _make_mask_time_ds(processed, config, cosD, sinD)

    # 8. Assemble output bundle
    bundle = {
        "data_processor": data_processor,
        "lakemask_sampling": lakemask_sampling,
        "mask_time_ds": mask_time_ds,
        "cosD": cosD,
        "sinD": sinD,
        "seasonal_processor": seasonal_processor,
    }

    # Add all processed datasets
    bundle.update(processed)

    # Add pre-DataProcessor datasets
    bundle.update(pre_dp_datasets)

    # Add in pre DP bathy and dist for AL masking
    for v in [('bathy', 'bathy_pre_dp'), ('dist_to_land', 'dist_to_land_pre_dp')]:
        if v[0] in standardized:
            bundle.update({v[1]: standardized[v[0]]})

    # pre_bathy = {'bathy_pre_dp': standardized['bathy'], 'dist_to_land_pre_dp': standardized['dist_to_land']}
    # bundle.update(pre_bathy)

    # Materialize the returned bundle so fresh preprocessing has the
    # same RAM-resident behavior as loading the processed cache.
    print("\nLoading preprocessed bundle into RAM...")
    from time import perf_counter

    for name, obj in bundle.items():
        if isinstance(obj, (xr.Dataset, xr.DataArray)):
            t0 = perf_counter()
            obj.load()
            print(
                f"  Materialized {name}: "
                f"{obj.nbytes / 1024 ** 3:.2f} GiB "
                f"in {perf_counter() - t0:.2f}s"
            )

    # 9. Save
    _save_cache(config, bundle)

    return bundle


# -----------------------------------------------------------------------
# Standardization
# -----------------------------------------------------------------------

def _standardize_all(raw_datasets: dict, config: PipelineConfig) -> dict:
    """Standardize coords and dates for all raw datasets."""
    standardized = {}

    # Variable rename map (common raw names -> clean names)
    rename_map = {
        "z": "bathymetry",
        "Band1": "bathymetry",
    }

    print("\nNow standardizing coordinates and dates...")
    for name, ds in raw_datasets.items():
        source_entry = config.data_sources[name]
        print(f"  standardizing {name}")
        # Rename time if needed (e.g., "date" -> "time")
        if "date" in ds.dims or "date" in ds.coords:
            ds = ds.rename({"date": "time"})

        # Ensure time is datetime
        if "time" in ds.coords:
            ds = ds.assign_coords(time=pd.to_datetime(ds.time.values))

        # Drop CRS if present
        if "crs" in ds.data_vars:
            ds = ds.drop_vars("crs")

        # Rename variables based on hint
        if source_entry.variable and source_entry.variable in ds.data_vars:
            target_name = rename_map.get(source_entry.variable, source_entry.variable)
            if target_name != source_entry.variable:
                ds = ds.rename({source_entry.variable: target_name})

        # Standardize spatial coords (lat/lon naming, ascending, -180 to 180)
        ds = standardize_coords(ds)

        # Standardize time to date-only
        if "time" in ds.coords:
            ds = standardize_dates(ds)

        # Replace declared sentinel/fill values with NaN (per-source, opt-in)
        fill_values = _resolve_fill_values(source_entry)
        if fill_values:
            print(f"    {name}: NaN-ing fill values {fill_values}")
        for fv in fill_values:
            ds = ds.where(ds != np.float32(fv), np.nan)  # This to deal with the 0.2 Flag value in SST
            # ds = ds.where(ds != fv, np.nan) # This was in place

        standardized[name] = ds

    return standardized


# -----------------------------------------------------------------------
# Coarsening
# -----------------------------------------------------------------------

def _coarsen_sources(raw_datasets: dict, config: PipelineConfig) -> dict:
    """
    Apply per-source coarsening based on coarsen_factor in config.

    Only coarsens sources that have a coarsen_factor set.
    Returns the dict with coarsened versions replacing originals.
    """
    print("\nNow applying per-source coarsening...")
    coarsened = {}

    for name, ds in raw_datasets.items():
        source = config.data_sources.get(name)

        # Skip derived datasets (like sst_anom) that aren't in data_sources
        if source is None:
            coarsened[name] = ds
            continue

        if source.coarsen_factor and source.coarsen_factor > 1:
            factor = source.coarsen_factor

            if "lat" in ds.dims and "lon" in ds.dims:
                ds_coarse = (
                    ds
                    .coarsen(lat=factor, lon=factor, boundary="trim")
                    .mean()
                    .compute()
                )

                # For mask: threshold back to binary
                roles = source.role if isinstance(source.role, list) else [source.role]
                if "mask" in roles:
                    for var in ds_coarse.data_vars:
                        ds_coarse[var] = xr.where(ds_coarse[var] >= 0.5, 1, 0)
                else:
                    # Fill NaN for non-mask static fields (land = 0)
                    ds_coarse = ds_coarse.fillna(0)

                print(f"  Coarsened {name}: factor={factor}, "
                      f"shape {dict(ds.sizes)} -> {dict(ds_coarse.sizes)}")
                coarsened[name] = ds_coarse
            else:
                print(f"  Warning: {name} has no lat/lon dims, skipping coarsen")
                coarsened[name] = ds
        else:
            coarsened[name] = ds

    return coarsened


# -----------------------------------------------------------------------
# Anomaly computation
# -----------------------------------------------------------------------

def _compute_anomalies(
    ds: xr.Dataset,
    seasonal_dir: Optional[Path] = None,
    fit_intervals: Optional[list] = None,
    name: str = "target",
    method: str = "harmonic",
    n_harmonics: int = 3,
    smooth_window: int = 15,
) -> tuple:
    """
    Remove a seasonal cycle fitted on `fit_intervals` (the training period)
    from the full record.
    """
    seasonal_processor = SeasonalCycleProcessor()
    seasonal_processor.calculate(
        ds,
        fit_intervals=fit_intervals,
        method=method,
        n_harmonics=n_harmonics,
        smooth_window=smooth_window,
    )

    md = seasonal_processor.metadata
    detail = {
        "monthly": "12 monthly means",
        "daily_doy": f"366 DOY means, smooth_window={md['smooth_window']}d",
        "harmonic": f"{md['n_harmonics']} annual harmonics",
    }[method]
    print(f"    method={method} ({detail})")
    print(f"    fit on {md['fit_n_timesteps']} steps "
          f"({md['fit_time_min']} → {md['fit_time_max']}) "
          f"from {md['fit_intervals']}")
    print(f"    applying to {str(ds.time.values.min())[:10]} → "
          f"{str(ds.time.values.max())[:10]}")

    if seasonal_dir is not None:
        seasonal_dir = Path(seasonal_dir)
        seasonal_dir.mkdir(parents=True, exist_ok=True)
        seasonal_processor.save(str(seasonal_dir), name=f"{name}_seasonal_cycle")

    anom = seasonal_processor.compute_anomalies(ds)

    n_in, n_out = ds.sizes["time"], anom.sizes["time"]
    if n_out != n_in:
        raise ValueError(
            f"Anomaly computation dropped {n_in - n_out} timesteps "
            f"({n_in} -> {n_out}). Incomplete climatology coverage."
        )

    for var in list(anom.data_vars):
        if not var.endswith("_anom"):
            anom = anom.rename({var: f"{var}_anom"})

    return anom, seasonal_processor


# -----------------------------------------------------------------------
# Lakemask extraction
# -----------------------------------------------------------------------

def _get_lakemask_sampling(standardized: dict, config: PipelineConfig) -> xr.Dataset:
    """
    Get the lakemask dataset for coordinate sampling.
    This is pre-DataProcessor (lat/lon coords, binary 0/1).
    """
    for name, source in config.data_sources.items():
        roles = source.role if isinstance(source.role, list) else [source.role]
        if "mask" in roles and name in standardized:
            return standardized[name].copy()

    raise ValueError("No data source with role='mask' found in config.")


# -----------------------------------------------------------------------
# DataProcessor fitting
# -----------------------------------------------------------------------

def _select_fit_slices(ds: xr.Dataset, fit_intervals: list) -> xr.Dataset:
    """
    Concatenate time slices from multiple fit intervals along the time dim.

    Parameters
    ----------
    ds : xr.Dataset
        A temporal dataset (must have a 'time' dim).
    fit_intervals : list[tuple[str, str]]
        Canonical list of (start, end) date-string pairs.

    Returns
    -------
    xr.Dataset
        Concatenation of ds.sel(time=slice(start, end)) over all intervals.
    """
    slices = [ds.sel(time=slice(s, e)) for s, e in fit_intervals]
    slices = [s for s in slices if s.sizes.get("time", 0) > 0]
    if not slices:
        raise ValueError(
            f"No data found in any fit_range interval: {fit_intervals}"
        )
    result = xr.concat(slices, dim="time") if len(slices) > 1 else slices[0]
    print(f"  fit slices: {len(slices)} interval(s) -> {result.sizes.get('time', 0)} time steps")
    return result


def _normalize_source(
    data_processor: DataProcessor,
    ds: xr.Dataset,
    source,
    fit_intervals: list,
) -> xr.Dataset:
    """Normalize using a source override or the existing temporal/static default."""
    temporal = "time" in ds.dims
    method = source.normalization_method or (
        "mean_std" if temporal else "min_max"
    )

    if source.normalization_bounds is not None:
        lower, upper = source.normalization_bounds

        # Register fixed parameters so DeepSensor does not estimate them.
        for var in ds.data_vars:
            data_processor.add_to_config(
                var,
                method="min_max",
                params={"min": lower, "max": upper},
            )
    else:
        # Fit parameters on training-period slices for temporal sources.
        fit_ds = _select_fit_slices(ds, fit_intervals) if temporal else ds
        data_processor(fit_ds, method=method)

    return data_processor(ds, method=method, assert_computed=True)


def _fit_and_process(config: PipelineConfig, standardized: dict) -> tuple:
    """
    Fit DataProcessor and process all datasets, ordered by role.

    Order:
        1. Target first (defines spatial normalization bounds)
        2. Target anomalies (if present)
        3. Temporal context datasets
        4. Static datasets (min_max)

    Returns (data_processor, processed_datasets_dict).
    """
    print("\nNow fitting DataProcessor and normalizing datasets...")
    data_processor = DataProcessor(x1_name="lat", x2_name="lon")
    processed = {}
    fit_intervals = config.preprocessing.fit_range

    # 1. Targets first: establish spatial coordinate normalization.
    for name, source in config.data_sources.items():
        roles = source.role if isinstance(source.role, list) else [source.role]
        if "target" not in roles:
            continue

        ds = standardized[name]
        if "time" not in ds.dims:
            continue

        print(f"  [target] normalizing: {name}")
        processed[name] = _normalize_source(
            data_processor, ds, source, fit_intervals
        )

        # Anomalies inherit the method, but not the raw-value physical bounds.
        anom_key = f"{name}_anom"
        if source.use_anomalies and anom_key in standardized:
            method = source.normalization_method or "mean_std"
            anom_ds = standardized[anom_key]

            data_processor(
                _select_fit_slices(anom_ds, fit_intervals),
                method=method,
            )
            processed[anom_key] = data_processor(
                anom_ds,
                method=method,
                assert_computed=True,
            )

    # 2. Temporal context sources.
    for name, source in config.data_sources.items():
        if name in processed:
            continue

        roles = source.role if isinstance(source.role, list) else [source.role]
        if "context" not in roles and "target" not in roles:
            continue

        ds = standardized[name]
        if "time" in ds.dims:
            print(f"  [context] normalizing: {name}")
            processed[name] = _normalize_source(
                data_processor, ds, source, fit_intervals
            )

    # 3. Static sources, including masks.
    for name, source in config.data_sources.items():
        if name in processed:
            continue

        ds = standardized[name]
        if "time" not in ds.dims:
            print(f"  [static] normalizing: {name}")
            processed[name] = _normalize_source(
                data_processor, ds, source, fit_intervals
            )

    return data_processor, processed


# -----------------------------------------------------------------------
# Temporal features
# -----------------------------------------------------------------------

def _get_reference_temporal_ds(processed: dict, config: PipelineConfig) -> xr.Dataset:
    """Get a reference temporal dataset (target) for building time features."""
    for name, source in config.data_sources.items():
        roles = source.role if isinstance(source.role, list) else [source.role]
        if "target" in roles:
            # Prefer anomaly version if it exists
            anom_key = f"{name}_anom"
            if source.use_anomalies and anom_key in processed:
                return processed[anom_key]
            if name in processed:
                return processed[name]

    # Fallback: first temporal dataset
    for name, ds in processed.items():
        if hasattr(ds, "dims") and "time" in ds.dims:
            return ds

    raise ValueError("No temporal dataset found for building time features.")


def _make_time_features(reference_ds: xr.Dataset) -> tuple:
    """Build circular day-of-year features matching a reference dataset's time range."""
    dates = pd.date_range(
        pd.to_datetime(reference_ds.time.values.min()),
        pd.to_datetime(reference_ds.time.values.max()),
        freq="D",
    )
    doy_ds = construct_circ_time_ds(dates, freq="D")
    cosD = standardize_dates(doy_ds["cos_D"])
    sinD = standardize_dates(doy_ds["sin_D"])
    return cosD, sinD


def _make_mask_time_ds(
    processed: dict,
    config: PipelineConfig,
    cosD: xr.DataArray,
    sinD: xr.DataArray,
) -> xr.Dataset:
    """Build the mask + temporal encoding context dataset."""
    # Find the processed mask dataset
    mask_ds = None
    for name, source in config.data_sources.items():
        roles = source.role if isinstance(source.role, list) else [source.role]
        if "mask" in roles and name in processed:
            mask_ds = processed[name]
            break

    if mask_ds is None:
        raise ValueError("No processed mask dataset found for mask_time_ds.")

    # Get the mask variable (first data_var in the mask dataset)
    mask_var = list(mask_ds.data_vars)[0]

    mask_time_ds = xr.Dataset({
        "mask": mask_ds[mask_var],
        "cos_D": cosD,
        "sin_D": sinD,
    })

    return mask_time_ds


# -----------------------------------------------------------------------
# Cache save / load
# -----------------------------------------------------------------------

def _cache_exists(processed_dir: Path, dp_dir: Path) -> bool:
    """Check if processed cache has minimum required files."""
    if not processed_dir.exists():
        return False
    if not dp_dir.exists():
        return False

    meta_path = processed_dir / "metadata.json"
    return meta_path.exists()


def _clean_encoding(ds: xr.Dataset) -> xr.Dataset:
    """Remove conflicting encoding attrs and problematic coordinates before saving."""
    ds = ds.copy()

    # Compute any lazy arrays (dask -> numpy)
    ds = ds.compute()

    # Drop problematic coordinates that aren't needed
    coords_to_drop = []
    for coord in ds.coords:
        if coord in ds.dims:
            continue  # keep dimension coordinates
        if ds[coord].dtype == object:
            coords_to_drop.append(coord)

    if coords_to_drop:
        ds = ds.drop_vars(coords_to_drop)

    # Clean encoding attrs on data variables
    for var in ds.data_vars:
        for attr in ["_FillValue", "missing_value"]:
            ds[var].attrs.pop(attr, None)
            ds[var].encoding.pop(attr, None)

    # Clean encoding on coordinate variables too
    for coord in ds.coords:
        for attr in ["_FillValue", "missing_value"]:
            if hasattr(ds[coord], "attrs"):
                ds[coord].attrs.pop(attr, None)
            if hasattr(ds[coord], "encoding"):
                ds[coord].encoding.pop(attr, None)

    return ds


def _save_cache(config: PipelineConfig, bundle: dict):
    """Save processed datasets and DataProcessor to disk."""
    print("\nNow saving processed cache to disk...")
    processed_dir = Path(config.paths.processed_dir)
    dp_dir = Path(config.paths.data_processor_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    dp_dir.mkdir(parents=True, exist_ok=True)

    # Save DataProcessor
    bundle["data_processor"].save(str(dp_dir))

    # Save any xr.Dataset or xr.DataArray in the bundle
    saved_datasets = []
    for name, obj in bundle.items():
        try:
            if isinstance(obj, xr.DataArray):
                obj_up = _clean_encoding(obj.to_dataset()).to_netcdf(processed_dir / f"{name}.nc")
                saved_datasets.append(name)
            elif isinstance(obj, xr.Dataset):
                obj_up = _clean_encoding(obj).to_netcdf(processed_dir / f"{name}.nc")
                saved_datasets.append(name)
        except Exception as e:
            print(f"Error saving {name}: {e}")

    # Metadata
    metadata = {
        "lake": config.lake,
        "environment": config.environment,
        "fit_range": list(config.preprocessing.fit_range),
        "climatology_method": config.preprocessing.climatology_method,
        "n_harmonics": config.preprocessing.n_harmonics,
        "smooth_window": config.preprocessing.smooth_window,
        "saved_datasets": saved_datasets,
        "saved_at": str(pd.Timestamp.now()),
    }
    with open(processed_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)

    print(f"  Saved {len(saved_datasets)} datasets: {saved_datasets}")
    print(f"Processed cache saved to: {processed_dir}")


@contextmanager
def processed_read_dir(processed_dir: Path, *, stage: bool):
    """Provide a read directory without changing persistent output paths."""
    if not stage:
        yield processed_dir
        return

    # /tmp worked in compute-node test.
    # Override with DEEPSENSOR_TMPDIR when needed.
    temp_root = Path(
        os.environ.get("DEEPSENSOR_TMPDIR", "/tmp")
    ).expanduser()

    if not temp_root.is_dir():
        raise FileNotFoundError(
            f"Temporary directory not found: {temp_root}"
        )

    # Copy only processed NetCDF files and cache metadata.
    files = [
        path
        for path in processed_dir.iterdir()
        if path.is_file()
        and (path.suffix == ".nc" or path.name == "metadata.json")
    ]

    required_bytes = sum(path.stat().st_size for path in files)
    free_bytes = shutil.disk_usage(temp_root).free

    # A preliminary capacity check; concurrent jobs can still consume space.
    if free_bytes < required_bytes * 1.1:
        raise RuntimeError(
            f"Insufficient staging space in {temp_root}: "
            f"cache is {required_bytes / 1024**3:.2f} GiB; "
            f"available space is {free_bytes / 1024**3:.2f} GiB. "
            "At least 10% additional headroom is required."
        )

    # Each invocation gets a unique directory, automatically cleaned up
    # when the with-block exits, including on ordinary exceptions.
    with tempfile.TemporaryDirectory(
        prefix="deepsensor-", dir=temp_root
    ) as tmp:
        read_dir = Path(tmp)
        t0 = perf_counter()

        print(
            f"Staging {len(files)} cache files "
            f"({required_bytes / 1024**3:.2f} GiB) "
            f"to {read_dir}"
        )

        for source in files:
            shutil.copyfile(source, read_dir / source.name)

        print(f"Staging complete in {perf_counter() - t0:.2f}s")
        yield read_dir

def load_processed_cache(config: PipelineConfig) -> dict:
    """Load the processed cache into RAM, staging locally on HPC."""
    print("\nNow loading processed cache from disk...")
    processed_dir = Path(config.paths.processed_dir)
    dp_dir = Path(config.paths.data_processor_dir)
    seasonal_dir = Path(config.paths.seasonal_dir)

    data_processor = DataProcessor(str(dp_dir))
    bundle = {"data_processor": data_processor}

    use_staging = config.environment == "hpc"
    load_start = perf_counter()

    with processed_read_dir(
        processed_dir, stage=use_staging
    ) as read_dir:
        # Read metadata from the selected read-cache directory.
        meta_path = read_dir / "metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                metadata = json.load(f)
            dataset_names = metadata.get("saved_datasets", [])
        else:
            dataset_names = [
                p.stem for p in read_dir.glob("*.nc")
            ]

        loaded_count = 0

        for name in dataset_names:
            path = read_dir / f"{name}.nc"
            if path.exists():
                t0 = perf_counter()

                # Materialize arrays before closing the file.
                with xr.open_dataset(path) as ds:
                    bundle[name] = ds.load()

                loaded_count += 1
                print(
                    f"  Loaded {name} into RAM: "
                    f"{bundle[name].nbytes / 1024**3:.2f} GiB "
                    f"in {perf_counter() - t0:.2f}s"
                )

    # All loaded arrays are now independent of the temporary files.
    print(
        f"Processed dataset loading complete: "
        f"{loaded_count}/{len(dataset_names)} datasets "
        f"in {perf_counter() - load_start:.2f}s "
        "(including staging and temporary-file cleanup)"
    )

    # Extract temporal features from mask_time_ds.
    if "mask_time_ds" in bundle:
        bundle["cosD"] = bundle["mask_time_ds"]["cos_D"]
        bundle["sinD"] = bundle["mask_time_ds"]["sin_D"]

    # Seasonal processor still loads from its persistent directory.
    bundle["seasonal_processor"] = None
    if seasonal_dir.exists():
        nc_files = sorted(
            seasonal_dir.glob("*_seasonal_cycle.nc")
        )
        meta_files = sorted(
            seasonal_dir.glob("*_seasonal_cycle_metadata.json")
        )
        if nc_files and meta_files:
            bundle["seasonal_processor"] = SeasonalCycleProcessor.load(
                str(nc_files[-1]), str(meta_files[-1])
            )

    if bundle["seasonal_processor"] is not None:
        print(
            "  Loaded seasonal processor "
            f"(id={bundle['seasonal_processor'].metadata.get('id', '?')})"
        )
    else:
        print("  No seasonal processor found in cache")

    return bundle

# def load_processed_cache(config: PipelineConfig) -> dict:
#     """Load previously saved processed bundle from disk."""
#     print("\nNow loading processed cache from disk...")
#     processed_dir = Path(config.paths.processed_dir)
#     dp_dir = Path(config.paths.data_processor_dir)
#     seasonal_dir = Path(config.paths.seasonal_dir)
#
#     data_processor = DataProcessor(str(dp_dir))
#     bundle = {"data_processor": data_processor}
#
#     # Load metadata to know what was saved
#     meta_path = processed_dir / "metadata.json"
#     if meta_path.exists():
#         with open(meta_path) as f:
#             metadata = json.load(f)
#         dataset_names = metadata.get("saved_datasets", [])
#     else:
#         # Fallback: load whatever .nc files exist
#         dataset_names = [p.stem for p in processed_dir.glob("*.nc")]
#
#     for name in dataset_names:
#         path = processed_dir / f"{name}.nc"
#         if path.exists():
#             from time import perf_counter
#
#             t0 = perf_counter()
#             with xr.open_dataset(path) as ds:
#                 bundle[name] = ds.load()
#
#             print(
#                 f"  Loaded {name} into RAM: "
#                 f"{bundle[name].nbytes / 1024 ** 3:.2f} GiB "
#                 f"in {perf_counter() - t0:.2f}s"
#             )
#             # bundle[name] = xr.open_dataset(path)
#
#     # Extract temporal features from mask_time_ds
#     if "mask_time_ds" in bundle:
#         bundle["cosD"] = bundle["mask_time_ds"]["cos_D"]
#         bundle["sinD"] = bundle["mask_time_ds"]["sin_D"]
#
#     # Load seasonal processor if available
#     bundle["seasonal_processor"] = None
#     if seasonal_dir.exists():
#         nc_files = sorted(seasonal_dir.glob("*_seasonal_cycle.nc"))
#         meta_files = sorted(seasonal_dir.glob("*_seasonal_cycle_metadata.json"))
#         if nc_files and meta_files:
#             bundle["seasonal_processor"] = SeasonalCycleProcessor.load(
#                 str(nc_files[-1]), str(meta_files[-1])
#             )
#
#     print(f"  Loaded {len(dataset_names)} cached datasets")
#     if bundle["seasonal_processor"] is not None:
#         print(f"  Loaded seasonal processor (id={bundle['seasonal_processor'].metadata.get('id', '?')})")
#     else:
#         print("  No seasonal processor found in cache")
#     return bundle
