"""
Unit tests for diffracc/data/apply_preprocessing.py's CutoutPreprocessor.

Built against the cutout_preprocessor_factory and cosmology fixtures (tests/conftest.py), so nothing here touches the
real Hardcastle catalogue, cutout files or settings - only tiny synthetic images and hand-built catalogue records.
"""
import dataclasses

import numpy as np
import pandas as pd
import pytest
import tomli_w

from diffracc.data import cutout_quality
from diffracc.rlf.agn_selection import select_non_contaminants, select_rlagn
from diffracc.settings.cosmology import CosmologySettings
from diffracc.utils import data_utils as du
from diffracc.utils import paths


class TestCalculateSNR:
    """
    Tests that CutoutPreprocessor._calculate_snr_vectorised and _calculate_snr_single produce the same results for the
    same inputs, and that they handle zero-noise cases correctly.
    """

    def test_vectorised_matches_single_for_nonzero_noise(self, cutout_preprocessor_factory):
        """Test that the vectorised S/N calculation matches the single-value calculation for non-zero noise values."""
        cp = cutout_preprocessor_factory()
        noise = np.array([2.0, 4.0])
        peak = np.array([10.0, 12.0])
        vectorised = cp._calculate_snr_vectorised(noise, peak)
        singles = np.array([cp._calculate_snr_single(n, p) for n, p in zip(noise, peak)])
        np.testing.assert_allclose(vectorised, singles)
        np.testing.assert_allclose(vectorised, [5.0, 3.0])

    def test_vectorised_returns_minus_one_for_zero_noise(self, cutout_preprocessor_factory):
        """Test that the vectorised S/N calculation returns -1 for zero noise values."""
        cp = cutout_preprocessor_factory()
        result = cp._calculate_snr_vectorised(np.array([0.0, 2.0]), np.array([10.0, 10.0]))
        np.testing.assert_allclose(result, [-1.0, 5.0])

    def test_single_returns_minus_one_for_zero_noise(self, cutout_preprocessor_factory):
        """Test that the single-value S/N calculation returns -1 for zero noise values."""
        cp = cutout_preprocessor_factory()
        assert cp._calculate_snr_single(0.0, 10.0) == -1


class TestIdentifyImageStatus:
    """Tests that CutoutPreprocessor correctly identifies broken and incomplete images based on NaN values."""

    def test_all_nan_image_is_broken_not_incomplete(self, cutout_preprocessor_factory):
        """Test that an image with all NaN values is identified as broken and not incomplete."""
        cp = cutout_preprocessor_factory()
        image = np.full((80, 80), np.nan)
        assert cp._identify_broken_source_single(image) == True
        assert cp._identify_incomplete_image_single(image) == False

    def test_some_nan_image_is_incomplete_not_broken(self, cutout_preprocessor_factory):
        """Test that an image with some NaN values is identified as incomplete and not broken."""
        cp = cutout_preprocessor_factory()
        image = np.ones((80, 80))
        image[0, 0] = np.nan
        assert cp._identify_incomplete_image_single(image) == True
        assert cp._identify_broken_source_single(image) == False

    def test_no_nan_image_is_neither(self, cutout_preprocessor_factory):
        """Test that an image with no NaN values is identified as neither broken nor incomplete."""
        cp = cutout_preprocessor_factory()
        image = np.ones((80, 80))
        assert cp._identify_broken_source_single(image) == False
        assert cp._identify_incomplete_image_single(image) == False


class _SyntheticCatalogue:
    """
    Two hand-built synthetic sources with known S/N/RLAGN-relevant quantities, shared by the vectorised and iterative
    flag-computation tests below so their outputs can be cross-checked against each other.
    """

    def __init__(self):
        """Builds a synthetic catalogue with two sources, each with a synthetic image and associated catalogue info."""
        # image A: interior peak = 10.0
        self.image_a = np.ones((80, 80))
        self.image_a[40, 40] = 10.0
        # image B: interior peak = 6.0
        self.image_b = np.full((80, 80), 3.0)
        self.image_b[40, 40] = 6.0

        self.dataset = pd.DataFrame([
            {'index': 0, 'pixel_values': self.image_a, 'broken': False, 'incomplete': False,
             'size': 0.0, 'S/N': 0.0, 'peak_flux': 0.0, 'rlagn': False},
            {'index': 1, 'pixel_values': self.image_b, 'broken': False, 'incomplete': False,
             'size': 0.0, 'S/N': 0.0, 'peak_flux': 0.0, 'rlagn': False},
        ])
        self.cat_info = [
            {'LAS': 10.0, 'Isl_rms': 0.5, 'mag_w1': 17.0, 'mag_w2': 15.0, 'mag_w3': 13.0, 'magerr_w3': 0.1,
             'L_144': 1e26, 'z_best': 0.3, 'Total_flux': 1000.0},  # mJy
            {'LAS': 20.0, 'Isl_rms': 1.0, 'mag_w1': 16.0, 'mag_w2': 14.0, 'mag_w3': 12.0, 'magerr_w3': 0.1,
             'L_144': 1e23, 'z_best': 0.5, 'Total_flux': 2000.0},  # mJy
        ]


class TestComputeFlags:
    """
    Cross-checks _compute_vectorised_flags and _compute_iterative_flags against each other and against
    hand-computed expected values, since both should implement the same per-image logic.
    """

    def _expected_rlagn(self, cp, cat, cosmo):
        """
        Compute the expected RLAGN flags for the synthetic catalogue, using the same logic as the CutoutPreprocessor.
        """
        # Recompute independently via select_rlagn with the same per-source arrays/units the flag-computation
        # methods themselves pass to it, cross-checking argument order/units rather than re-deriving the astro.
        wise_1_mag = np.array([r['mag_w1'] for r in cat.cat_info])
        wise_2_mag = np.array([r['mag_w2'] for r in cat.cat_info])
        wise_3_mag = np.array([r['mag_w3'] for r in cat.cat_info])
        wise_3_magerr = np.array([r['magerr_w3'] for r in cat.cat_info])
        luminosities = np.array([r['L_144'] for r in cat.cat_info])
        redshifts = np.array([r['z_best'] for r in cat.cat_info])
        total_fluxes = np.array([r['Total_flux'] / 1000 for r in cat.cat_info])  # convert from mJy to Jy
        return select_rlagn(wise_1_mag, wise_2_mag, wise_3_mag, wise_3_magerr, luminosities, redshifts, total_fluxes,
                            cosmo=cosmo, exclusive=cp.exclusive)[0]

    def test_vectorised_flags_match_hand_computed_values(self, cutout_preprocessor_factory, flat_lcdm_cosmo):
        """Test that _compute_vectorised_flags produces the expected values for the synthetic catalogue."""
        cp = cutout_preprocessor_factory()
        cat = _SyntheticCatalogue()

        cp._compute_vectorised_flags(cat.dataset, cat.cat_info, flat_lcdm_cosmo)

        np.testing.assert_allclose(cat.dataset['size'].to_numpy(dtype=float), [10.0, 20.0])
        np.testing.assert_allclose(cat.dataset['peak_flux'].to_numpy(dtype=float), [10000.0, 6000.0])
        np.testing.assert_allclose(cat.dataset['S/N'].to_numpy(dtype=float), [20000.0, 6000.0])
        np.testing.assert_array_equal(cat.dataset['rlagn'].to_numpy(), self._expected_rlagn(cp, cat, flat_lcdm_cosmo))

    def test_iterative_flags_match_hand_computed_values(self, cutout_preprocessor_factory, flat_lcdm_cosmo):
        """Test that _compute_iterative_flags produces the expected values for the synthetic catalogue."""
        cp = cutout_preprocessor_factory()
        cat = _SyntheticCatalogue()

        cp._compute_iterative_flags(cat.dataset, cat.cat_info, flat_lcdm_cosmo)

        np.testing.assert_allclose(cat.dataset['size'].to_numpy(dtype=float), [10.0, 20.0])
        np.testing.assert_allclose(cat.dataset['peak_flux'].to_numpy(dtype=float), [10000.0, 6000.0])
        np.testing.assert_allclose(cat.dataset['S/N'].to_numpy(dtype=float), [20000.0, 6000.0])
        np.testing.assert_array_equal(cat.dataset['rlagn'].to_numpy(), self._expected_rlagn(cp, cat, flat_lcdm_cosmo))

    def test_vectorised_and_iterative_agree(self, cutout_preprocessor_factory, flat_lcdm_cosmo):
        """
        Test that _compute_vectorised_flags and _compute_iterative_flags produce the same results for the same inputs.
        """
        cp = cutout_preprocessor_factory()
        cat_v = _SyntheticCatalogue()
        cat_i = _SyntheticCatalogue()

        cp._compute_vectorised_flags(cat_v.dataset, cat_v.cat_info, flat_lcdm_cosmo)
        cp._compute_iterative_flags(cat_i.dataset, cat_i.cat_info, flat_lcdm_cosmo)

        pd.testing.assert_series_equal(cat_v.dataset['size'], cat_i.dataset['size'], check_dtype=False)
        pd.testing.assert_series_equal(cat_v.dataset['S/N'], cat_i.dataset['S/N'], check_dtype=False)
        pd.testing.assert_series_equal(cat_v.dataset['rlagn'], cat_i.dataset['rlagn'], check_dtype=False)

    def test_broken_and_incomplete_images_are_skipped(self, cutout_preprocessor_factory, flat_lcdm_cosmo):
        """
        Test that broken and incomplete images are skipped during flag computation, leaving their default values intact.
        """
        cp = cutout_preprocessor_factory()
        cat = _SyntheticCatalogue()
        cat.dataset.loc[1, 'broken'] = True

        cp._compute_iterative_flags(cat.dataset, cat.cat_info, flat_lcdm_cosmo)

        # untouched default values for the broken row
        assert cat.dataset.loc[1, 'size'] == 0.0
        assert cat.dataset.loc[1, 'S/N'] == 0.0
        # the valid row was still processed
        assert cat.dataset.loc[0, 'S/N'] == pytest.approx(20000.0)

    def test_vectorised_skips_broken_images_too(self, cutout_preprocessor_factory, flat_lcdm_cosmo):
        """
        The vectorised counterpart of the test above. Every intermediate array in _compute_vectorised_flags is
        restricted to the valid rows, so a single broken image used to make the per-row results the wrong length to
        write back - this is the case that never arises when all images are valid.
        """
        cp = cutout_preprocessor_factory()
        cat = _SyntheticCatalogue()
        cat.dataset.loc[1, 'broken'] = True

        cp._compute_vectorised_flags(cat.dataset, cat.cat_info, flat_lcdm_cosmo)

        assert cat.dataset.loc[1, 'size'] == 0.0
        assert cat.dataset.loc[1, 'S/N'] == 0.0
        assert cat.dataset.loc[0, 'size'] == pytest.approx(10.0)
        assert cat.dataset.loc[0, 'S/N'] == pytest.approx(20000.0)


class TestDropContaminantsOnlyMode:
    """
    Tests the drop_contaminants_only selection mode, which swaps the 'rlagn' column's meaning from "is in the H25
    RLAGN sample" to "is not a known SFG/RQQ contaminant". The two only differ for sources that cannot be classified,
    so these use a catalogue containing one such source.
    """

    @staticmethod
    def _mixed_catalogue():
        """
        A two-source catalogue: index 0 is a clean, classifiable RLAGN; index 1 has no WISE data at all, so it fails
        the H25 sample gate and can never be classified - the case the two modes disagree on.
        """
        cat = _SyntheticCatalogue()
        cat.cat_info[1] = {'LAS': 20.0, 'Isl_rms': 1.0,
                           'mag_w1': np.nan, 'mag_w2': np.nan, 'mag_w3': np.nan, 'magerr_w3': np.nan,
                           'L_144': 1e26, 'z_best': 0.5, 'Total_flux': 2000.0}  # mJy
        return cat

    def test_unclassifiable_source_kept_in_contaminant_mode_but_dropped_otherwise(self,
                                                                                  cutout_preprocessor_factory,
                                                                                  flat_lcdm_cosmo):
        """
        Test that the WISE-less source is flagged True under drop_contaminants_only and False under the default
        RLAGN-sample selection, which is the whole reason the mode exists.
        """
        default_cp = cutout_preprocessor_factory(drop_contaminants_only=False)
        contaminant_cp = cutout_preprocessor_factory(drop_contaminants_only=True)

        default_cat, contaminant_cat = self._mixed_catalogue(), self._mixed_catalogue()
        default_cp._compute_vectorised_flags(default_cat.dataset, default_cat.cat_info, flat_lcdm_cosmo)
        contaminant_cp._compute_vectorised_flags(contaminant_cat.dataset, contaminant_cat.cat_info, flat_lcdm_cosmo)

        # The classifiable RLAGN survives either way...
        assert bool(default_cat.dataset.loc[0, 'rlagn']) is True
        assert bool(contaminant_cat.dataset.loc[0, 'rlagn']) is True
        # ...but the source that cannot be classified is only kept when we're removing contaminants alone.
        assert bool(default_cat.dataset.loc[1, 'rlagn']) is False
        assert bool(contaminant_cat.dataset.loc[1, 'rlagn']) is True

    def test_vectorised_and_iterative_agree_in_contaminant_mode(self, cutout_preprocessor_factory, flat_lcdm_cosmo):
        """Test that both flag-computation paths dispatch to the same selection, so they can't drift apart."""
        cp = cutout_preprocessor_factory(drop_contaminants_only=True)
        vectorised_cat, iterative_cat = self._mixed_catalogue(), self._mixed_catalogue()

        cp._compute_vectorised_flags(vectorised_cat.dataset, vectorised_cat.cat_info, flat_lcdm_cosmo)
        cp._compute_iterative_flags(iterative_cat.dataset, iterative_cat.cat_info, flat_lcdm_cosmo)

        np.testing.assert_array_equal(vectorised_cat.dataset['rlagn'].values,
                                      iterative_cat.dataset['rlagn'].values)

    def test_matches_select_non_contaminants_directly(self, cutout_preprocessor_factory, flat_lcdm_cosmo):
        """Test that the flags written match calling select_non_contaminants with the same arrays/units."""
        cp = cutout_preprocessor_factory(drop_contaminants_only=True)
        cat = self._mixed_catalogue()
        cp._compute_vectorised_flags(cat.dataset, cat.cat_info, flat_lcdm_cosmo)

        expected = select_non_contaminants(
            np.array([r['mag_w1'] for r in cat.cat_info]),
            np.array([r['mag_w2'] for r in cat.cat_info]),
            np.array([r['mag_w3'] for r in cat.cat_info]),
            np.array([r['magerr_w3'] for r in cat.cat_info]),
            np.array([r['L_144'] for r in cat.cat_info]),
            np.array([r['z_best'] for r in cat.cat_info]),
            np.array([r['Total_flux'] / 1000 for r in cat.cat_info]),  # convert from mJy to Jy
            cosmo=flat_lcdm_cosmo)

        np.testing.assert_array_equal(cat.dataset['rlagn'].values, expected)


class TestContaminationFlagIntegration:
    """
    Tests CutoutPreprocessor._compute_contamination_flags, which delegates to contamination.compute_from_catalogues.
    That call loads the 1 GB component catalogue, so it is monkeypatched here - these tests only check the wiring:
    when it runs, when it is skipped, how its output is written back, and the alignment guard.
    """

    def test_skips_catalogue_load_when_both_drops_disabled(self, cutout_preprocessor_factory, monkeypatch):
        """Test that neither drop enabled means the component catalogue is never touched."""
        cp = cutout_preprocessor_factory(drop_foreign_contaminated=False, drop_cropped=False)
        monkeypatch.setattr(cutout_quality, "compute_from_catalogues",
                            lambda *a, **k: pytest.fail("catalogue must not load when both drops are disabled"))
        dataset = pd.DataFrame({"index": [0, 1]})
        cp._compute_contamination_flags(dataset)  # returns early, no exception, no columns added
        assert "foreign_contaminant" not in dataset.columns

    def test_writes_back_flags_when_enabled(self, cutout_preprocessor_factory, monkeypatch):
        """Test that the flags returned by compute_from_catalogues are written into the dataset by position."""
        cp = cutout_preprocessor_factory(drop_foreign_contaminated=True, drop_cropped=True)
        fake = pd.DataFrame({"foreign_contaminant": [True, False], "cropped": [False, True]})
        monkeypatch.setattr(cutout_quality, "compute_from_catalogues", lambda *a, **k: fake)
        dataset = pd.DataFrame({"index": [0, 1]})
        cp._compute_contamination_flags(dataset)
        assert dataset["foreign_contaminant"].tolist() == [True, False]
        assert dataset["cropped"].tolist() == [False, True]

    def test_raises_when_flags_misaligned_with_dataset(self, cutout_preprocessor_factory, monkeypatch):
        """Test that a flag table of the wrong length is caught rather than silently misaligning sources."""
        cp = cutout_preprocessor_factory(drop_foreign_contaminated=True, drop_cropped=True)
        fake = pd.DataFrame({"foreign_contaminant": [True], "cropped": [False]})  # only 1 row
        monkeypatch.setattr(cutout_quality, "compute_from_catalogues", lambda *a, **k: fake)
        dataset = pd.DataFrame({"index": [0, 1, 2]})  # 3 rows
        with pytest.raises(AssertionError):
            cp._compute_contamination_flags(dataset)


class TestOutputLocations:
    """
    Tests where CutoutPreprocessor.apply_preprocessing saves the cleaned dataset, its cuts summary and its cosmology.
    Loading the cutouts, computing the flags and writing the HDF5 file are monkeypatched out, so these tests check only
    the locations written to and the cosmology the flags are given.
    """

    @staticmethod
    def _run(cp, monkeypatch, output_file_path):
        """
        Run apply_preprocessing on one source that passes every cut; return the path the dataset was saved to, and the
        cosmology the flags were computed with.
        """
        dataset = pd.DataFrame([{'index': 0, 'pixel_values': np.ones((2, 2)), 'broken': False, 'incomplete': False,
                                 'size': 10.0, 'S/N': 100.0, 'peak_flux': 1.0, 'rlagn': True}])
        monkeypatch.setattr(cp, "_load_initial_dataset", lambda catalogue_path: (dataset, np.zeros(1), None))
        flag_cosmologies = []
        monkeypatch.setattr(cp, "_compute_iterative_flags",
                            lambda dataset, cat_info, cosmo: flag_cosmologies.append(cosmo))
        saved_paths = []
        monkeypatch.setattr(du, "save_to_hdf5", lambda **kwargs: saved_paths.append(kwargs["save_path"]))

        cp.apply_preprocessing(output_file_path=output_file_path)

        assert len(saved_paths) == 1 and len(flag_cosmologies) == 1
        return saved_paths[0], flag_cosmologies[0]

    @pytest.mark.parametrize("selection, dataset_name", [
        ({}, "snr5_peak500_inclusive"),
        ({"exclusive": True}, "snr5_peak500_exclusive"),
        ({"drop_contaminants_only": True}, "snr5_peak500_noncontaminant"),
    ])
    def test_default_saves_a_dataset_named_after_its_cuts(self, cutout_preprocessor_factory, monkeypatch, workspace,
                                                          cosmology_toml, selection, dataset_name):
        """
        Test that "default" names the dataset after its cuts and saves it, with its cuts summary, at the dataset
        locations in paths.py, making the datasets folder if needed.
        """
        cp = cutout_preprocessor_factory(drop_foreign_contaminated=False, drop_cropped=False, **selection)

        saved_path, _ = self._run(cp, monkeypatch, "default")

        assert saved_path == paths.dataset_h5(dataset_name)
        assert paths.dataset_cuts(dataset_name).exists()

    @pytest.mark.parametrize("as_argument", [lambda path: path, str], ids=["Path", "str"])
    def test_given_path_keeps_its_cuts_summary_beside_it(self, cutout_preprocessor_factory, monkeypatch, tmp_path,
                                                         cosmology_toml, as_argument):
        """Test that a given path is saved to as is, with its cuts summary beside it, making its folder if needed."""
        cp = cutout_preprocessor_factory(drop_foreign_contaminated=False, drop_cropped=False)
        output_path = tmp_path / "new_folder" / "my_dataset.h5"

        saved_path, _ = self._run(cp, monkeypatch, as_argument(output_path))

        assert saved_path == output_path
        assert (tmp_path / "new_folder" / "my_dataset.txt").exists()

    def test_no_path_saves_to_the_default_dataset(self, cutout_preprocessor_factory, monkeypatch, tmp_path,
                                                  cosmology_toml):
        """Test that no output path means the default dataset, paths.DATASET_PATH_H5, with its cuts summary beside it."""
        default_path = tmp_path / "datasets" / "default_dataset.h5"
        monkeypatch.setattr(paths, "DATASET_PATH_H5", default_path)
        cp = cutout_preprocessor_factory(drop_foreign_contaminated=False, drop_cropped=False)

        saved_path, _ = self._run(cp, monkeypatch, None)

        assert saved_path == default_path
        assert default_path.with_suffix(".txt").exists()

    def test_freezes_the_cosmology_beside_the_dataset(self, cutout_preprocessor_factory, monkeypatch, workspace,
                                                      cosmology_toml, cosmology_settings, flat_lcdm_cosmo):
        """
        Test that the top-level cosmology is frozen into the dataset's folder on first use, and is the one the flags
        are computed with.
        """
        cp = cutout_preprocessor_factory(drop_foreign_contaminated=False, drop_cropped=False)

        _, flag_cosmology = self._run(cp, monkeypatch, "default")

        frozen = paths.dataset_dir("snr5_peak500_inclusive") / paths.COSMOLOGY_CONFIG.name
        assert CosmologySettings.from_toml(frozen) == cosmology_settings
        assert flag_cosmology == flat_lcdm_cosmo

    def test_flags_use_the_cosmology_already_frozen_beside_the_dataset(self, cutout_preprocessor_factory, monkeypatch,
                                                                         workspace, cosmology_toml):
        """
        Test that rebuilding a dataset computes its flags with the cosmology frozen in its folder, not the top-level
        one.
        """
        frozen_settings = CosmologySettings(h=0.5, Tcmb0=0.0, Om0=0.25, alpha=0.8)
        frozen = paths.dataset_dir("snr5_peak500_inclusive", create=True) / paths.COSMOLOGY_CONFIG.name
        frozen.write_text(tomli_w.dumps(dataclasses.asdict(frozen_settings)), encoding="utf-8")
        cp = cutout_preprocessor_factory(drop_foreign_contaminated=False, drop_cropped=False)

        _, flag_cosmology = self._run(cp, monkeypatch, "default")

        assert flag_cosmology == frozen_settings.to_astropy()
