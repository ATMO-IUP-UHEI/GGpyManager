import logging
from pathlib import Path

import pandas as pd
import xarray as xr
from dask.diagnostics.progress import ProgressBar

import ggpymanager as ggp
from ggpymanager.io.file_api import warn_legacy_output_file, yearly_output_path

DEFAULT_LOSS_TYPES = ["rmse", "regularized", "compound"]


def _yearly_periods(
    time_start, time_end
) -> list[tuple[int, pd.Timestamp, pd.Timestamp]]:
    """Split a period into calendar years.

    Parameters
    ----------
    time_start, time_end : str | datetime-like
        Inclusive start and end of the period.

    Returns
    -------
    list of (year, start, end)
        One entry per calendar year touched by the period. The first and last
        entries are clipped to ``time_start`` and ``time_end``; all other
        entries cover the full year. ``end`` is inclusive.
    """
    start = pd.Timestamp(time_start)
    end = pd.Timestamp(time_end)
    if end < start:
        raise ValueError(f"time_end ({end}) is before time_start ({start}).")
    periods = []
    for year in range(start.year, end.year + 1):
        year_start = pd.Timestamp(year=year, month=1, day=1)
        year_end = pd.Timestamp(year=year + 1, month=1, day=1) - pd.Timedelta(1, "ns")
        periods.append((year, max(start, year_start), min(end, year_end)))
    return periods


def _matching_periods(config) -> list[tuple[int, pd.Timestamp, pd.Timestamp]]:
    return _yearly_periods(
        config["matching"]["time_start"], config["matching"]["time_end"]
    )


def _get_loss_types(config) -> list[str]:
    if "loss_types" in config["matching"]:
        loss_types = config["matching"]["loss_types"]
        logging.info(f"Using specified loss types: {loss_types}")
    else:
        loss_types = DEFAULT_LOSS_TYPES
        logging.info(f"No loss types specified in config, using default: {loss_types}")
    return loss_types


def _compute_matching_loss_dataset(
    meteo_measurements: xr.Dataset,
    model_meteo: xr.Dataset,
    gral_meteo: xr.Dataset,
    loss_types: list[str],
) -> xr.Dataset:
    """Compute all matching losses (with and without filter) for one period."""
    losses = []
    for filter in [False, True]:
        for loss_type in loss_types:
            loss = ggp.analysis.compute_matching_loss(
                meteo_measurements["u_wind"],
                meteo_measurements["v_wind"],
                model_meteo["u"].T,
                model_meteo["v"].T,
                matching=loss_type,
                filter=filter,
                synoptic_wind_speed=gral_meteo["speed"] if filter else None,
                global_radiation=(
                    meteo_measurements["global_radiation"].mean("station")
                    if filter
                    else None
                ),
                stab_class_catalog=gral_meteo["stab_class"] if filter else None,
            )
            loss = loss.expand_dims("loss_type")
            loss.name = "matching_loss"
            loss["loss_type"] = [f"{loss_type} - filter: {filter}"]
            loss = loss.astype("float32")
            losses.append(loss)
    matching_loss = xr.concat(losses, dim="loss_type")
    assert isinstance(
        matching_loss, xr.DataArray
    ), f"Variable 'matching_loss' is not a DataArray, got {type(matching_loss)}"
    matching_loss = matching_loss.to_dataset(name="matching_loss")  # type: ignore
    n_stations_per_time = (
        meteo_measurements["u_wind"].notnull() & meteo_measurements["v_wind"].notnull()
    ).sum("station")
    matching_loss["n_stations_per_time"] = n_stations_per_time
    matching_loss["n_stations_per_time"].attrs = {
        "long_name": "Number of stations with valid measurements per time step",
    }
    matching_loss["sim_id"].attrs = {"long_name": "Simulation ID", "units": "1"}
    matching_loss.attrs["title"] = (
        "Matching loss between GRAMM/GRAL simulations and meteorological measurements"
    )
    return matching_loss


def generate_matching_loss_file(config):
    """Compute the matching loss and save one file per year of the matching period.

    Files are written to ``<output_path>/matching_loss_<year>.nc``. Years whose
    file already exists are skipped. Measurements are opened lazily and only
    the data of the year being processed is loaded into memory.
    """
    output_path = Path(config["output_path"])
    pending = []
    for year, start, end in _matching_periods(config):
        path = yearly_output_path(output_path, ggp.config.MATCHING_LOSS_FILE_NAME, year)
        if path.exists():
            logging.info(
                f"Matching loss file already exists at {path}, not overwriting."
            )
        else:
            pending.append((year, start, end, path))
    if not pending:
        return

    legacy_path = output_path / ggp.config.MATCHING_LOSS_FILE_NAME
    if legacy_path.exists():
        logging.info(
            f"Ignoring legacy matching loss file {legacy_path}; "
            "writing per-year files instead."
        )

    model_meteo = ggp.load("model_meteo_catalog", config)
    fp = Path(config["gral_meteo_path"]) / "meteo.nc"
    logging.info(f"Opening GRAL meteo from {fp}")
    gral_meteo = xr.open_dataset(fp)
    loss_types = _get_loss_types(config)

    fp = Path(config["meteo_path"]) / "meteo.nc"
    logging.info(f"Opening meteo measurements from {fp}")
    with xr.open_dataset(fp) as meteo:
        for year, start, end, path in pending:
            logging.info(f"Computing matching loss for {year} ({start} to {end})...")
            meteo_measurements = meteo.sel(
                station=model_meteo["station"], time=slice(start, end)
            ).load()
            if meteo_measurements.sizes["time"] == 0:
                logging.warning(f"No measurements found for {year}, skipping.")
                continue
            matching_loss = _compute_matching_loss_dataset(
                meteo_measurements, model_meteo, gral_meteo, loss_types
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            logging.info(f"Saving matching loss for {year} to {path}")
            ggp.io.writers.save_netcdf_with_cf_check(
                matching_loss, path, ignore_tests=True
            )


def _timeseries_paths(output_path: Path, year: int) -> dict[str, Path]:
    return {
        "concentration": yearly_output_path(
            output_path, ggp.config.CONCENTRATION_TIMESERIES_FILE_NAME, year
        ),
        "gramm_meteo": yearly_output_path(
            output_path, ggp.config.GRAMM_METEO_TIMESERIES_FILE_NAME, year
        ),
        "gral_meteo": yearly_output_path(
            output_path, ggp.config.GRAL_METEO_TIMESERIES_FILE_NAME, year
        ),
    }


def _open_matching_loss_for_year(
    output_path: Path, year: int, start: pd.Timestamp, end: pd.Timestamp
) -> xr.Dataset:
    """Load the matching loss of one year.

    Falls back to slicing the legacy single ``matching_loss.nc`` (with a
    deprecation warning) if the yearly file does not exist.
    """
    path = yearly_output_path(output_path, ggp.config.MATCHING_LOSS_FILE_NAME, year)
    if path.exists():
        logging.info(f"Loading matching loss for {year} from {path}")
        return xr.load_dataset(path)
    legacy_path = output_path / ggp.config.MATCHING_LOSS_FILE_NAME
    if legacy_path.exists():
        warn_legacy_output_file(legacy_path)
        with xr.open_dataset(legacy_path) as ds:
            return ds.sel(time=slice(start, end)).load()
    raise FileNotFoundError(
        f"Matching loss file {path} not found. Run `ggpy match` first."
    )


def _select_time(da: xr.DataArray, start, end) -> xr.DataArray:
    if "time" in da.dims:
        return da.sel(time=slice(start, end))
    return da


def _check_temporal_factor_coverage(
    temporal_factor: xr.DataArray, matching_loss: xr.Dataset, year: int
) -> None:
    fmt = "%Y-%m-%d %H:%M"
    matching_period = matching_loss["time"][[0, -1]].dt.strftime(fmt).values
    factor_period = temporal_factor["time"][[0, -1]].dt.strftime(fmt).values
    logging.info(
        f"Matched period for {year}: {matching_period[0]} to {matching_period[1]}"
    )
    if not (
        factor_period[0] <= matching_period[0]
        and factor_period[1] >= matching_period[1]
    ):
        raise ValueError(
            f"Temporal factors ({factor_period[0]} to {factor_period[1]}) do not "
            f"cover the matching period of {year}. Please provide temporal factors "
            f"that cover {matching_period[0]} to {matching_period[1]}."
        )


def _best_sim_ids(matching_loss: xr.Dataset, n_best: int) -> xr.DataArray:
    return xr.concat(
        [
            ggp.analysis.get_sim_ids(
                matching_loss.matching_loss.sel(loss_type=lt), n_best=n_best
            )
            for lt in matching_loss.loss_type.values
        ],
        dim="loss_type",
    )


def _open_timeseries_inputs(config) -> dict:
    """Open all inputs of the timeseries generation lazily."""
    inputs = {}
    fp = Path(config["gramm_meteo_path"]) / "meteo.nc"
    logging.info(f"Opening GRAMM meteo from {fp}")
    inputs["gramm_meteo"] = xr.open_mfdataset(fp)
    fp = Path(config["gral_meteo_path"]) / "meteo.nc"
    logging.info(f"Opening GRAL meteo from {fp}")
    inputs["gral_meteo"] = xr.open_mfdataset(fp)
    fp = Path(config["gral_co2_path"]) / "co2.nc"
    logging.info(f"Opening GRAL concentration from {fp}")
    inputs["gral_concentration"] = xr.open_mfdataset(fp)["concentration"]
    fp = config["temporal_profiles_path"]
    logging.info(f"Opening temporal profiles from {fp}")
    inputs["temporal_factor"] = xr.open_dataset(fp)["temporal"]
    fp = config["source_groups_path"]
    logging.info(f"Loading source groups from {fp}")
    inputs["source_groups"] = xr.load_dataset(fp)
    inputs["pressure"] = ggp.load("pressure", config).pressure
    inputs["temperature"] = ggp.load("temperature", config).temperature
    return inputs


def _concentration_by_type(
    gral_concentration: xr.DataArray, source_groups: xr.Dataset
) -> xr.DataArray:
    """Sum the GRAL concentration catalog per source type (time independent)."""
    logging.info("Summing GRAL concentration per source type...")
    k = (
        (gral_concentration.groupby(source_groups["type"]).sum())
        .astype("float32")
        .compute()
    ).chunk("auto")
    logging.info(f"GRAL concentration chunk sizes: {k.chunks}")
    return k


def _concentration_timeseries(
    k: xr.DataArray,
    inputs: dict,
    matching_loss: xr.Dataset,
    sim_ids: xr.DataArray,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> xr.Dataset:
    k = k.sel(sim_id=sim_ids)
    # Convert to ppm
    k = ggp.utils.ugm3_to_ppm(
        k,
        "co2",
        P_local=_select_time(inputs["pressure"], start, end),
        T_local=_select_time(inputs["temperature"], start, end),
    )
    f = inputs["temporal_factor"].sel(time=slice(start, end)).astype("float32")
    concentration_timeseries = (k * f).to_dataset(name="co2_timeseries")
    loss = matching_loss.matching_loss.sel(sim_id=sim_ids)
    concentration_timeseries.coords["loss_diff"] = loss - loss.sel(best_sim_id=0)
    concentration_timeseries["loss_diff"].attrs = {
        "long_name": "Difference in matching loss to best simulation",
        "units": loss.attrs.get("units", ""),
    }
    return concentration_timeseries


def _generate_timeseries_for_year(
    year, start, end, paths, inputs, output_path, n_best_sims, get_k
) -> None:
    matching_loss = _open_matching_loss_for_year(output_path, year, start, end)
    if matching_loss.sizes["time"] == 0:
        logging.warning(f"Matching loss for {year} has no time steps, skipping.")
        return
    _check_temporal_factor_coverage(inputs["temporal_factor"], matching_loss, year)
    logging.info(f"Selecting {n_best_sims} best matching simulation IDs for {year}.")
    sim_ids = _best_sim_ids(matching_loss, n_best_sims)

    if not paths["concentration"].exists():
        logging.info(f"Calculating concentration time series for {year}...")
        concentration_timeseries = _concentration_timeseries(
            get_k(), inputs, matching_loss, sim_ids, start, end
        )
        logging.info(f"Saving concentration timeseries to {paths['concentration']}")
        with ProgressBar():
            ggp.io.writers.save_netcdf_with_cf_check(
                concentration_timeseries, paths["concentration"], ignore_tests=True
            )

    for model in ("gramm", "gral"):
        path = paths[f"{model}_meteo"]
        if path.exists():
            continue
        logging.info(f"Generating {model.upper()} meteo time series for {year}...")
        meteo_timeseries = (
            inputs[f"{model}_meteo"]
            .sel(sim_id=sim_ids.sel(best_sim_id=0))
            .astype("float32")
        )
        logging.info(f"Saving {model.upper()} meteo timeseries to {path}")
        ggp.io.writers.save_netcdf_with_cf_check(
            meteo_timeseries, path, ignore_tests=True
        )


def generate_timeseries(config):
    """Generate concentration and meteo timeseries, one file per year.

    For every year of the matching period, writes
    ``concentration_timeseries_<year>.nc``, ``gramm_meteo_timeseries_<year>.nc``
    and ``gral_meteo_timeseries_<year>.nc`` to ``output_path``. Each file is
    skipped if it already exists. The matching loss is read from the yearly
    ``matching_loss_<year>.nc``, falling back to the deprecated single
    ``matching_loss.nc``. Inputs are opened lazily and only the year being
    processed is loaded.
    """
    output_path = Path(config["output_path"])
    pending = []
    for year, start, end in _matching_periods(config):
        paths = _timeseries_paths(output_path, year)
        if all(p.exists() for p in paths.values()):
            logging.info(
                f"Timeseries files for {year} already exist, not overwriting: "
                + ", ".join(str(p) for p in paths.values())
            )
        else:
            pending.append((year, start, end, paths))
    if not pending:
        return

    inputs = _open_timeseries_inputs(config)
    n_best_sims = config["matching"].get("n_best_simulations", 1)

    # The per-type concentration sum is expensive and the same for every year:
    # compute it once, and only if a concentration file is actually missing.
    k_cache = {}

    def get_k():
        if "k" not in k_cache:
            k_cache["k"] = _concentration_by_type(
                inputs["gral_concentration"], inputs["source_groups"]
            )
        return k_cache["k"]

    for year, start, end, paths in pending:
        _generate_timeseries_for_year(
            year, start, end, paths, inputs, output_path, n_best_sims, get_k
        )
