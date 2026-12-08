"""Unit tests for cli_functions module.

Tests for the CLI functions that generate matching loss files,
timeseries data, and other output files with CF compliance.
"""

from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import ggpymanager as ggp
from ggpymanager import cli_functions


class TestGenerateMatchingLossFile:
    """Tests for generate_matching_loss_file function."""

    @pytest.fixture
    def sample_gramm_meteo(self):
        """Create sample GRAMM meteo dataset."""
        n_sims = 10
        n_stations = 3
        return xr.Dataset(
            {
                "u": (
                    ["sim_id", "station"],
                    np.random.randn(n_sims, n_stations).astype("float32"),
                    {"long_name": "U wind component", "units": "m s-1"},
                ),
                "v": (
                    ["sim_id", "station"],
                    np.random.randn(n_sims, n_stations).astype("float32"),
                    {"long_name": "V wind component", "units": "m s-1"},
                ),
                "speed": (
                    ["sim_id"],
                    np.random.rand(n_sims).astype("float32") * 10,
                    {"long_name": "Wind speed", "units": "m s-1"},
                ),
                "stab_class": (
                    ["sim_id"],
                    np.random.randint(1, 7, n_sims),
                    {"long_name": "Stability class"},
                ),
            },
            coords={
                "sim_id": np.arange(1, n_sims + 1),
                "station": ["station_1", "station_2", "station_3"],
            },
            attrs={"Conventions": "CF-1.11", "history": "Created for testing"},
        )

    @pytest.fixture
    def sample_gral_meteo(self):
        """Create sample GRAL meteo dataset."""
        n_sims = 10
        n_stations = 3
        return xr.Dataset(
            {
                "u": (
                    ["sim_id", "station"],
                    np.random.randn(n_sims, n_stations).astype("float32"),
                    {"long_name": "U wind component", "units": "m s-1"},
                ),
                "v": (
                    ["sim_id", "station"],
                    np.random.randn(n_sims, n_stations).astype("float32"),
                    {"long_name": "V wind component", "units": "m s-1"},
                ),
                "speed": (
                    ["sim_id"],
                    np.random.rand(n_sims).astype("float32") * 10,
                    {"long_name": "Wind speed", "units": "m s-1"},
                ),
                "stab_class": (
                    ["sim_id"],
                    np.random.randint(1, 7, n_sims),
                    {"long_name": "Stability class"},
                ),
            },
            coords={
                "sim_id": np.arange(1, n_sims + 1),
                "station": ["station_1", "station_2", "station_3"],
            },
            attrs={"Conventions": "CF-1.11", "history": "Created for testing"},
        )

    @pytest.fixture
    def sample_meteo_measurements(self):
        """Create sample meteorological measurements."""
        n_times = 24
        n_stations = 3
        times = np.arange(
            "2020-01-01", "2020-01-02", dtype="datetime64[h]"
        )
        return xr.Dataset(
            {
                "u_wind": (
                    ["time", "station"],
                    np.random.randn(n_times, n_stations).astype("float32"),
                    {"long_name": "U wind component", "units": "m s-1"},
                ),
                "v_wind": (
                    ["time", "station"],
                    np.random.randn(n_times, n_stations).astype("float32"),
                    {"long_name": "V wind component", "units": "m s-1"},
                ),
                "global_radiation": (
                    ["time", "station"],
                    np.random.rand(n_times, n_stations).astype("float32") * 800,
                    {"long_name": "Global radiation", "units": "W m-2"},
                ),
            },
            coords={
                "time": times,
                "station": ["station_1", "station_2", "station_3"],
            },
            attrs={"Conventions": "CF-1.11", "history": "Created for testing"},
        )

    @pytest.fixture
    def matching_config(self, tmp_path):
        """Create a sample config for matching loss generation."""
        output_path = tmp_path / "output"
        output_path.mkdir()
        return {
            "output_path": str(output_path),
            "gramm_meteo_path": str(tmp_path / "gramm"),
            "gral_meteo_path": str(tmp_path / "gral"),
            "meteo_path": str(tmp_path / "meteo"),
            "matching": {
                "stations": {
                    "station_1": "gramm",
                    "station_2": "gral",
                    "station_3": "gramm",
                },
                "time_start": "2020-01-01",
                "time_end": "2020-01-01 23:00",
            },
        }

    def test_matching_loss_file_not_overwritten_if_exists(
        self, tmp_path, matching_config, caplog
    ):
        """Test that existing yearly matching loss file is not overwritten."""
        caplog.set_level("INFO")
        output_path = Path(matching_config["output_path"])
        matching_file = output_path / "matching_loss_2020.nc"
        matching_file.write_text("existing data")

        cli_functions.generate_matching_loss_file(matching_config)

        assert "already exists" in caplog.text
        assert matching_file.read_text() == "existing data"

    @pytest.fixture
    def two_year_setup(
        self, tmp_path, matching_config, sample_gramm_meteo, sample_gral_meteo
    ):
        """Write inputs covering 2019-12-31 12:00 to 2020-01-01 11:00."""
        times = pd.date_range("2019-12-31 12:00", periods=24, freq="h")
        rng = np.random.default_rng(0)
        meteo = xr.Dataset(
            {
                name: (["time", "station"], rng.random((24, 3)).astype("float32"))
                for name in ["u_wind", "v_wind", "global_radiation"]
            },
            coords={"time": times, "station": ["station_1", "station_2", "station_3"]},
        )
        (tmp_path / "meteo").mkdir()
        meteo.to_netcdf(tmp_path / "meteo" / "meteo.nc")
        (tmp_path / "gral").mkdir()
        sample_gral_meteo.to_netcdf(tmp_path / "gral" / "meteo.nc")
        config = dict(matching_config)
        config["matching"] = dict(
            matching_config["matching"],
            time_start="2019-12-31 12:00",
            time_end="2020-01-01 11:00",
            loss_types=["rmse"],
        )
        return config

    @staticmethod
    def _fake_matching_loss(u, v, u_model, v_model, **kwargs):
        return xr.DataArray(
            np.zeros((u.sizes["time"], u_model.sizes["sim_id"])),
            coords={"time": u["time"], "sim_id": u_model["sim_id"]},
            dims=["time", "sim_id"],
        )

    def test_matching_loss_split_into_yearly_files(
        self, two_year_setup, sample_gramm_meteo
    ):
        """A period spanning two years yields one file per year."""
        config = two_year_setup
        output_path = Path(config["output_path"])
        with patch.object(ggp, "load", return_value=sample_gramm_meteo), patch.object(
            ggp.analysis,
            "compute_matching_loss",
            side_effect=self._fake_matching_loss,
        ):
            cli_functions.generate_matching_loss_file(config)

        assert not (output_path / ggp.config.MATCHING_LOSS_FILE_NAME).exists()
        for year, first, last in [
            (2019, "2019-12-31T12:00", "2019-12-31T23:00"),
            (2020, "2020-01-01T00:00", "2020-01-01T11:00"),
        ]:
            with xr.open_dataset(output_path / f"matching_loss_{year}.nc") as ds:
                assert ds.sizes["time"] == 12
                assert str(ds["time"].values[0])[:16] == first
                assert str(ds["time"].values[-1])[:16] == last
                assert list(ds["loss_type"].values) == [
                    "rmse - filter: False",
                    "rmse - filter: True",
                ]
                assert "n_stations_per_time" in ds

    def test_only_missing_years_are_computed(self, two_year_setup, sample_gramm_meteo):
        """Years whose file exists are skipped, the others are computed."""
        config = two_year_setup
        output_path = Path(config["output_path"])
        existing = output_path / "matching_loss_2019.nc"
        existing.write_text("existing data")
        with patch.object(ggp, "load", return_value=sample_gramm_meteo), patch.object(
            ggp.analysis,
            "compute_matching_loss",
            side_effect=self._fake_matching_loss,
        ) as compute:
            cli_functions.generate_matching_loss_file(config)

        assert existing.read_text() == "existing data"
        assert (output_path / "matching_loss_2020.nc").exists()
        # One call per loss type and filter setting, for 2020 only
        assert compute.call_count == 2
        for call in compute.call_args_list:
            assert (call.args[0]["time"].dt.year == 2020).all()


class TestYearlyPeriods:
    """Tests for splitting a period into calendar years."""

    def test_single_year(self):
        periods = cli_functions._yearly_periods("2020-01-01", "2020-12-31 23:00")
        assert periods == [
            (2020, pd.Timestamp("2020-01-01"), pd.Timestamp("2020-12-31 23:00"))
        ]

    def test_partial_first_and_last_year(self):
        periods = cli_functions._yearly_periods("2015-06-01", "2017-03-31 23:00")
        assert [p[0] for p in periods] == [2015, 2016, 2017]
        assert periods[0][1] == pd.Timestamp("2015-06-01")
        assert periods[0][2] > pd.Timestamp("2015-12-31 23:59:59")
        assert periods[0][2] < pd.Timestamp("2016-01-01")
        assert periods[1][1] == pd.Timestamp("2016-01-01")
        assert periods[1][2] < pd.Timestamp("2017-01-01")
        assert periods[2][1] == pd.Timestamp("2017-01-01")
        assert periods[2][2] == pd.Timestamp("2017-03-31 23:00")

    def test_slices_do_not_overlap(self):
        times = pd.date_range("2015-12-31 20:00", "2016-01-01 03:00", freq="h")
        da = xr.DataArray(np.arange(len(times)), coords={"time": times})
        periods = cli_functions._yearly_periods(times[0], times[-1])
        sizes = [da.sel(time=slice(s, e)).size for _, s, e in periods]
        assert sizes == [4, 4]

    def test_end_before_start_raises(self):
        with pytest.raises(ValueError):
            cli_functions._yearly_periods("2020-01-02", "2020-01-01")


def _matching_loss_dataset(times):
    n_sims = 4
    rng = np.random.default_rng(1)
    return xr.Dataset(
        {
            "matching_loss": (
                ["loss_type", "time", "sim_id"],
                rng.random((2, len(times), n_sims)).astype("float32"),
            )
        },
        coords={
            "loss_type": ["rmse - filter: False", "rmse - filter: True"],
            "time": times,
            "sim_id": np.arange(1, n_sims + 1),
        },
    )


def _load_config(output_path):
    return {
        "output_path": str(output_path),
        "meteo_path": "unused",
        "co2_measurements_path": "unused",
        "data_path": "unused",
        "source_groups_path": "unused",
        "area_id_path": "unused",
        "temporal_profiles_path": "unused",
        "gramm_meteo_path": "unused",
        "gral_meteo_path": "unused",
        "gral_co2_path": "unused",
        "domain": {"gramm": {"conf_path": "unused"}, "gral": {"conf_path": "unused"}},
    }


class TestLoadYearlyOutputs:
    """Tests for loading per-year output files with ggp.load."""

    def test_yearly_files_are_combined(self, tmp_path):
        times = pd.date_range("2019-12-31 12:00", periods=24, freq="h")
        ds = _matching_loss_dataset(times)
        ds.sel(time="2019").to_netcdf(tmp_path / "matching_loss_2019.nc")
        ds.sel(time="2020").to_netcdf(tmp_path / "matching_loss_2020.nc")

        loaded = ggp.load("matching_loss", _load_config(tmp_path))

        assert loaded.sizes["time"] == 24
        xr.testing.assert_allclose(loaded.load(), ds)

    def test_legacy_file_fallback_warns(self, tmp_path):
        times = pd.date_range("2020-01-01", periods=5, freq="h")
        _matching_loss_dataset(times).to_netcdf(tmp_path / "matching_loss.nc")

        with pytest.warns(DeprecationWarning, match="legacy"):
            loaded = ggp.load("matching_loss", _load_config(tmp_path))

        assert loaded.sizes["time"] == 5

    def test_yearly_files_take_precedence_over_legacy(self, tmp_path):
        times = pd.date_range("2020-01-01", periods=5, freq="h")
        _matching_loss_dataset(times).to_netcdf(tmp_path / "matching_loss.nc")
        _matching_loss_dataset(times[:2]).to_netcdf(
            tmp_path / "matching_loss_2020.nc"
        )

        loaded = ggp.load("matching_loss", _load_config(tmp_path))

        assert loaded.sizes["time"] == 2

    def test_missing_output_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            ggp.load("concentration_timeseries", _load_config(tmp_path))


class TestGenerateTimeseries:
    """Tests for the per-year generate_timeseries function."""

    @pytest.fixture
    def timeseries_inputs(self):
        n_sims, stations, sources = 4, ["s1", "s2"], 3
        rng = np.random.default_rng(2)
        times = pd.date_range("2019-12-31 12:00", periods=24, freq="h")

        def meteo():
            return xr.Dataset(
                {"u": (["sim_id", "station"], rng.random((n_sims, 2)))},
                coords={"sim_id": np.arange(1, n_sims + 1), "station": stations},
            )

        return {
            "gramm_meteo": meteo(),
            "gral_meteo": meteo(),
            "gral_concentration": xr.DataArray(
                rng.random((n_sims, 2, sources)),
                coords={
                    "sim_id": np.arange(1, n_sims + 1),
                    "station": stations,
                    "source": np.arange(sources),
                },
                dims=["sim_id", "station", "source"],
            ),
            "source_groups": xr.Dataset(
                {"type": ("source", ["traffic", "heating", "traffic"])},
                coords={"source": np.arange(sources)},
            ),
            "temporal_factor": xr.DataArray(
                rng.random((24, 2)),
                coords={"time": times, "type": ["heating", "traffic"]},
                dims=["time", "type"],
            ),
            "pressure": xr.DataArray(
                np.full((24, 2), 101325.0),
                coords={"time": times, "station": stations},
                dims=["time", "station"],
            ),
            "temperature": xr.DataArray(
                np.full((24, 2), 288.0),
                coords={"time": times, "station": stations},
                dims=["time", "station"],
            ),
        }

    @pytest.fixture
    def timeseries_config(self, tmp_path):
        return {
            "output_path": str(tmp_path),
            "matching": {
                "time_start": "2019-12-31 12:00",
                "time_end": "2020-01-01 11:00",
                "n_best_simulations": 2,
            },
        }

    def _write_yearly_matching_loss(self, tmp_path):
        times = pd.date_range("2019-12-31 12:00", periods=24, freq="h")
        ds = _matching_loss_dataset(times)
        ds.sel(time="2019").to_netcdf(tmp_path / "matching_loss_2019.nc")
        ds.sel(time="2020").to_netcdf(tmp_path / "matching_loss_2020.nc")

    def test_timeseries_split_into_yearly_files(
        self, tmp_path, timeseries_config, timeseries_inputs
    ):
        self._write_yearly_matching_loss(tmp_path)
        with patch.object(
            cli_functions, "_open_timeseries_inputs", return_value=timeseries_inputs
        ):
            cli_functions.generate_timeseries(timeseries_config)

        for year in (2019, 2020):
            for name in [
                "concentration_timeseries",
                "gramm_meteo_timeseries",
                "gral_meteo_timeseries",
            ]:
                with xr.open_dataset(tmp_path / f"{name}_{year}.nc") as ds:
                    assert ds.sizes["time"] == 12
                    assert (ds["time"].dt.year == year).all()
        with xr.open_dataset(tmp_path / "concentration_timeseries_2020.nc") as ds:
            assert ds["co2_timeseries"].sizes["best_sim_id"] == 2
            assert "loss_diff" in ds.coords

    def test_legacy_matching_loss_fallback_warns(
        self, tmp_path, timeseries_config, timeseries_inputs
    ):
        times = pd.date_range("2019-12-31 12:00", periods=24, freq="h")
        _matching_loss_dataset(times).to_netcdf(tmp_path / "matching_loss.nc")
        with patch.object(
            cli_functions, "_open_timeseries_inputs", return_value=timeseries_inputs
        ), pytest.warns(DeprecationWarning, match="legacy"):
            cli_functions.generate_timeseries(timeseries_config)

        with xr.open_dataset(tmp_path / "gral_meteo_timeseries_2019.nc") as ds:
            assert ds.sizes["time"] == 12

    def test_existing_yearly_files_are_skipped(self, tmp_path, timeseries_config):
        for year in (2019, 2020):
            for name in [
                "concentration_timeseries",
                "gramm_meteo_timeseries",
                "gral_meteo_timeseries",
            ]:
                (tmp_path / f"{name}_{year}.nc").write_text("existing")
        with patch.object(cli_functions, "_open_timeseries_inputs") as open_inputs:
            cli_functions.generate_timeseries(timeseries_config)
        open_inputs.assert_not_called()

    def test_missing_matching_loss_raises(self, tmp_path, timeseries_config):
        with patch.object(cli_functions, "_open_timeseries_inputs", return_value={}):
            with pytest.raises(FileNotFoundError, match="ggpy match"):
                cli_functions.generate_timeseries(timeseries_config)

    def test_temporal_factor_not_covering_year_raises(
        self, tmp_path, timeseries_config, timeseries_inputs
    ):
        self._write_yearly_matching_loss(tmp_path)
        timeseries_inputs["temporal_factor"] = timeseries_inputs[
            "temporal_factor"
        ].sel(time="2019")
        with patch.object(
            cli_functions, "_open_timeseries_inputs", return_value=timeseries_inputs
        ):
            with pytest.raises(ValueError, match="2020"):
                cli_functions.generate_timeseries(timeseries_config)


class TestSaveNetcdfWithCfCheck:
    """Tests for save_netcdf_with_cf_check function."""

    @pytest.fixture
    def cf_compliant_dataset(self):
        """Create a CF-compliant dataset."""
        return xr.Dataset(
            {
                "wind_speed": (
                    ["x", "y"],
                    np.random.randn(10, 10).astype("float32"),
                    {
                        "long_name": "Wind speed",
                        "units": "m s-1",
                    },
                ),
            },
            coords={
                "x": (
                    ["x"],
                    np.arange(10),
                    {"long_name": "X coordinate", "units": "m"},
                ),
                "y": (
                    ["y"],
                    np.arange(10),
                    {"long_name": "Y coordinate", "units": "m"},
                ),
            },
            attrs={
                "Conventions": "CF-1.11",
                "title": "Test dataset",
                "history": f"Created on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            },
        )

    @pytest.fixture
    def cf_compliant_dataset_with_iteration(self):
        """Create a CF-compliant dataset with iteration dimension."""
        n_iter = 5
        n_sims = 3
        return xr.Dataset(
            {
                "simulation_time": (
                    ["sim_id", "iteration"],
                    np.random.rand(n_sims, n_iter).astype("float32") * 100,
                    {
                        "long_name": "Simulation time",
                        "units": "s",
                        "description": "Total simulation time",
                    },
                ),
                "divergence": (
                    ["sim_id", "iteration"],
                    np.random.rand(n_sims, n_iter).astype("float32") * 0.01,
                    {
                        "long_name": "Simulation divergence",
                        "description": "Maximum divergence value",
                    },
                ),
            },
            coords={
                "sim_id": (
                    ["sim_id"],
                    np.arange(1, n_sims + 1),
                    {
                        "long_name": "Simulation ID",
                        "description": "Unique identifier for each simulation",
                    },
                ),
                "iteration": (
                    ["iteration"],
                    np.arange(n_iter),
                    {
                        "long_name": "Iteration step",
                        "description": "Iteration step index",
                    },
                ),
            },
            attrs={
                "Conventions": "CF-1.11",
                "title": "Simulation status log",
                "history": f"Created on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            },
        )

    def test_save_cf_compliant_dataset_succeeds(self, tmp_path, cf_compliant_dataset):
        """Test that a CF-compliant dataset is saved successfully."""
        output_path = tmp_path / "output.nc"

        result = ggp.io.writers.save_netcdf_with_cf_check(
            cf_compliant_dataset, output_path
        )

        assert result is True
        assert output_path.exists()

    def test_save_cf_compliant_dataset_with_iteration_succeeds(
        self, tmp_path, cf_compliant_dataset_with_iteration
    ):
        """Test that a CF-compliant dataset with iteration dimension is saved."""
        output_path = tmp_path / "status_log.nc"

        result = ggp.io.writers.save_netcdf_with_cf_check(
            cf_compliant_dataset_with_iteration, output_path
        )

        assert result is True
        assert output_path.exists()

        # Verify the file can be read back
        ds = xr.open_dataset(output_path)
        assert "iteration" in ds.dims
        assert "sim_id" in ds.dims
        ds.close()

    def test_saved_dataset_has_correct_attributes(
        self, tmp_path, cf_compliant_dataset_with_iteration
    ):
        """Test that saved dataset preserves CF attributes."""
        output_path = tmp_path / "status_log.nc"

        ggp.io.writers.save_netcdf_with_cf_check(
            cf_compliant_dataset_with_iteration, output_path
        )

        ds = xr.open_dataset(output_path)

        # Check global attributes
        assert ds.attrs["Conventions"] == "CF-1.11"
        assert "history" in ds.attrs

        # Check variable attributes
        assert ds["simulation_time"].attrs["long_name"] == "Simulation time"
        assert ds["simulation_time"].attrs["units"] == "s"

        # Check coordinate attributes
        assert ds["sim_id"].attrs["long_name"] == "Simulation ID"
        assert ds["iteration"].attrs["long_name"] == "Iteration step"

        ds.close()

    def test_non_cf_compliant_dataset_fails(self, tmp_path):
        """Test that a non-CF-compliant dataset fails to save."""
        # Create dataset without required CF attributes
        non_compliant_ds = xr.Dataset(
            {
                "data": (["time"], np.random.randn(10)),
            },
            coords={
                "time": np.arange(10),  # Named 'time' but no standard_name
            },
        )

        output_path = tmp_path / "non_compliant.nc"

        result = ggp.io.writers.save_netcdf_with_cf_check(non_compliant_ds, output_path)

        assert result is False
        assert not output_path.exists()

    def test_iteration_dimension_set_as_unlimited(
        self, tmp_path, cf_compliant_dataset_with_iteration
    ):
        """Test that iteration dimension is set as unlimited."""
        output_path = tmp_path / "status_log.nc"

        ggp.io.writers.save_netcdf_with_cf_check(
            cf_compliant_dataset_with_iteration, output_path
        )

        # Check unlimited dimension using netCDF4
        import netCDF4

        nc = netCDF4.Dataset(output_path, "r")
        assert nc.dimensions["iteration"].isunlimited()
        nc.close()


class TestStatusLogCfCompliance:
    """Tests for status log CF compliance in Catalog."""

    @pytest.fixture
    def gramm_asset_catalog_for_cf(self, gramm_asset_catalog):
        """Provide the gramm asset catalog fixture."""
        return gramm_asset_catalog

    def test_status_log_is_cf_compliant(self, gramm_asset_catalog_for_cf):
        """Test that the status log created by Catalog is CF compliant."""
        from ggpymanager.models.catalog import Catalog

        catalog = Catalog(gramm_asset_catalog_for_cf, model="gramm")

        status_log_path = gramm_asset_catalog_for_cf / ggp.config.STATUS_LOG_FILE_NAME
        assert status_log_path.exists()

        # Load and verify CF attributes
        ds = xr.open_dataset(status_log_path)

        # Check global attributes
        assert ds.attrs.get("Conventions") == "CF-1.11"
        assert "history" in ds.attrs
        assert "title" in ds.attrs

        # Check that iteration is used instead of time
        assert "iteration" in ds.dims
        assert "time" not in ds.dims

        # Check coordinate attributes
        assert "long_name" in ds["sim_id"].attrs
        assert "long_name" in ds["iteration"].attrs

        # Check variable attributes have long_name
        for var in ds.data_vars:
            assert "long_name" in ds[var].attrs, f"Variable '{var}' missing long_name"

        ds.close()

    def test_status_log_variable_metadata(self, gramm_asset_catalog_for_cf):
        """Test that status log variables have proper metadata."""
        from ggpymanager.models.catalog import Catalog

        catalog = Catalog(gramm_asset_catalog_for_cf, model="gramm")

        status_log_path = gramm_asset_catalog_for_cf / ggp.config.STATUS_LOG_FILE_NAME
        ds = xr.open_dataset(status_log_path)

        # Check specific expected variables and their metadata
        expected_vars_with_units = {
            "simulation_time": "s",
            "simulation_timestep": "s",
            "disk_space_bytes": "bytes",
        }

        for var, expected_unit in expected_vars_with_units.items():
            if var in ds.data_vars:
                assert ds[var].attrs.get("units") == expected_unit, (
                    f"Variable '{var}' has incorrect units: "
                    f"expected '{expected_unit}', got '{ds[var].attrs.get('units')}'"
                )

        ds.close()


class TestOutputDatasetCfCompliance:
    """Tests for CF compliance of output datasets in CLI functions."""

    @pytest.fixture
    def sample_numeric_dataset(self):
        """Create a sample CF-compliant dataset with numeric coordinates only."""
        n_times = 24
        n_sims = 10
        ds = xr.Dataset(
            {
                "matching_loss": (
                    ["time_index", "sim_id"],
                    np.random.rand(n_times, n_sims).astype("float32"),
                    {
                        "long_name": "Matching loss",
                        "description": "Loss function value for wind matching",
                    },
                ),
                "n_stations_per_time": (
                    ["time_index"],
                    np.full(n_times, 3, dtype="int32"),
                    {
                        "long_name": "Number of stations with valid measurements per time step",
                    },
                ),
            },
            coords={
                "time_index": (
                    ["time_index"],
                    np.arange(n_times),
                    {
                        "long_name": "Time index",
                        "description": "Index for time dimension",
                    },
                ),
                "sim_id": (
                    ["sim_id"],
                    np.arange(1, n_sims + 1),
                    {"long_name": "Simulation ID"},
                ),
            },
            attrs={
                "Conventions": "CF-1.11",
                "title": "Matching loss data",
                "history": f"Created on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            },
        )
        return ds

    def test_numeric_dataset_is_cf_compliant(
        self, tmp_path, sample_numeric_dataset
    ):
        """Test that a properly formatted numeric dataset passes CF check."""
        output_path = tmp_path / "matching_loss.nc"

        result = ggp.io.writers.save_netcdf_with_cf_check(
            sample_numeric_dataset, output_path
        )

        assert result is True
        assert output_path.exists()

    def test_dataset_variables_have_metadata(
        self, tmp_path, sample_numeric_dataset
    ):
        """Test that dataset variables have proper metadata."""
        output_path = tmp_path / "matching_loss.nc"

        ggp.io.writers.save_netcdf_with_cf_check(
            sample_numeric_dataset, output_path
        )

        ds = xr.open_dataset(output_path)
        
        # Check that data variables have long_name
        for var in ds.data_vars:
            assert "long_name" in ds[var].attrs, f"Variable '{var}' missing long_name"

        # Check that coordinates have long_name
        for coord in ds.coords:
            assert "long_name" in ds[coord].attrs, f"Coordinate '{coord}' missing long_name"
            
        ds.close()
