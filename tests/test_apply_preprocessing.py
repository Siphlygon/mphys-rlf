"""
Unit tests for diffracc/data/apply_preprocessing.py's CutoutPreprocessor.

Built against the cutout_preprocessor_factory, preprocessing and cosmology fixtures (tests/conftest.py), which build
each preprocessor for a dataset in a temporary workspace, so nothing here touches the real Hardcastle catalogue,
cutout files, datasets or settings - only tiny synthetic images and hand-built catalogue records.
"""
import argparse
import dataclasses

import numpy as np
import pandas as pd
import pytest
import tomli_w

from diffracc.data import cutout_quality
from diffracc.data.apply_preprocessing import _build_argument_parser
from diffracc.rlf.agn_selection import select_non_contaminants, select_rlagn
from diffracc.settings.cosmology import CosmologySettings
from diffracc.settings.preprocessing import PreprocessingSettings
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
    """Tests that CutoutPreprocessor._build_dataframe marks broken and incomplete images by their NaN values."""

    def test_all_nan_image_is_broken_not_incomplete(self, cutout_preprocessor_factory):
        """Test that an image with all NaN values, as a missing cutout has, is marked broken and not incomplete."""
        dataset = cutout_preprocessor_factory()._build_dataframe(np.full((1, 80, 80), np.nan))
        assert dataset["broken"].tolist() == [True]
        assert dataset["incomplete"].tolist() == [False]

    def test_some_nan_image_is_incomplete_not_broken(self, cutout_preprocessor_factory):
        """Test that an image with a single NaN value is marked incomplete and not broken."""
        images = np.ones((1, 80, 80))
        images[0, 0, 0] = np.nan
        dataset = cutout_preprocessor_factory()._build_dataframe(images)
        assert dataset["broken"].tolist() == [False]
        assert dataset["incomplete"].tolist() == [True]

    def test_no_nan_image_is_neither(self, cutout_preprocessor_factory):
        """Test that an image with no NaN values is marked neither broken nor incomplete."""
        dataset = cutout_preprocessor_factory()._build_dataframe(np.ones((1, 80, 80)))
        assert dataset["broken"].tolist() == [False]
        assert dataset["incomplete"].tolist() == [False]

    def test_each_image_is_marked_by_its_own_values(self, cutout_preprocessor_factory):
        """Test that in a stack of images each flag lands on the image it describes."""
        images = np.ones((4, 80, 80))
        images[1] = np.nan
        images[3, 10:, :] = np.nan
        dataset = cutout_preprocessor_factory()._build_dataframe(images)
        assert dataset["broken"].tolist() == [False, True, False, False]
        assert dataset["incomplete"].tolist() == [False, False, False, True]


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
                            cosmo=cosmo, exclusive=cp.settings.selection == "rlagn_exclusive")[0]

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


class TestNonContaminantSelection:
    """
    Tests the "non_contaminant" selection, which swaps the 'rlagn' column's meaning from "is in the H25 RLAGN sample"
    to "is not a known SFG/RQQ contaminant". The two only differ for sources that cannot be classified, so these use a
    catalogue containing one such source.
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
        Test that the WISE-less source is flagged True under the "non_contaminant" selection and False under the
        default RLAGN-sample selection, which is the whole reason the selection exists.
        """
        default_cp = cutout_preprocessor_factory(selection="rlagn_inclusive")
        contaminant_cp = cutout_preprocessor_factory(selection="non_contaminant")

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
        cp = cutout_preprocessor_factory(selection="non_contaminant")
        vectorised_cat, iterative_cat = self._mixed_catalogue(), self._mixed_catalogue()

        cp._compute_vectorised_flags(vectorised_cat.dataset, vectorised_cat.cat_info, flat_lcdm_cosmo)
        cp._compute_iterative_flags(iterative_cat.dataset, iterative_cat.cat_info, flat_lcdm_cosmo)

        np.testing.assert_array_equal(vectorised_cat.dataset['rlagn'].values,
                                      iterative_cat.dataset['rlagn'].values)

    def test_matches_select_non_contaminants_directly(self, cutout_preprocessor_factory, flat_lcdm_cosmo):
        """Test that the flags written match calling select_non_contaminants with the same arrays/units."""
        cp = cutout_preprocessor_factory(selection="non_contaminant")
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


class TestExclusiveSelection:
    """
    Tests the "rlagn_exclusive" selection, which differs from the inclusive one only for sources in the H25 sample with
    no W3 magnitude error, too little data to classify as an SFG or RQQ.
    """

    @staticmethod
    def _catalogue_with_unclassifiable_w3():
        """A two-source catalogue whose second source passes the H25 sample gate but has no W3 magnitude error."""
        cat = _SyntheticCatalogue()
        cat.cat_info[1] = {**cat.cat_info[1], 'magerr_w3': np.nan}
        return cat

    def test_source_without_w3_data_kept_inclusively_but_dropped_exclusively(self, cutout_preprocessor_factory,
                                                                           flat_lcdm_cosmo):
        """
        Test that a source with too little W3 data to classify is kept by the inclusive selection and dropped by the
        exclusive one, while a classifiable RLAGN is kept by both.
        """
        flags = {}
        for selection in ("rlagn_inclusive", "rlagn_exclusive"):
            cat = self._catalogue_with_unclassifiable_w3()
            cutout_preprocessor_factory(selection=selection)._compute_vectorised_flags(cat.dataset, cat.cat_info,
                                                                                       flat_lcdm_cosmo)
            flags[selection] = cat.dataset['rlagn'].astype(bool).tolist()
        assert flags["rlagn_inclusive"] == [True, True]
        assert flags["rlagn_exclusive"] == [True, False]


def _catalogue(*changes: dict) -> np.recarray:
    """A catalogue of classifiable RLAGN, one per dictionary, each with that dictionary's columns changed."""
    return pd.DataFrame([{**_SyntheticCatalogue().cat_info[0], **change} for change in changes]).to_records(index=False)


class TestCountSelectionReasons:
    """Tests that CutoutPreprocessor._count_selection_reasons gives the reason each source was removed."""

    BRIGHT_W3 = {'mag_w1': 16.0, 'mag_w2': 14.0, 'mag_w3': 12.0, 'z_best': 0.5}
    SFG = {**BRIGHT_W3, 'L_144': 1e23}
    RQQ = {**BRIGHT_W3, 'L_144': 1e25}

    # A different number of sources for each reason, so that no two reasons can be swapped unnoticed
    REMOVED = [
        {'z_best': np.nan}, {'z_best': 0.005}, {'L_144': np.nan},
        {'z_best': np.nan, 'mag_w3': np.nan, 'Total_flux': 1.0},  # fails every check
        {'mag_w1': np.nan}, {'mag_w2': np.nan}, {'mag_w3': np.nan, 'Total_flux': 1.0},
        {'Total_flux': 1.0},  # mJy
        *[SFG] * 5,
        *[RQQ] * 2,
    ]

    def test_each_source_is_counted_once_under_the_first_reason_that_applies(self, cutout_preprocessor_factory,
                                                                            flat_lcdm_cosmo):
        """Test the count for each reason, and their order, including sources that fail more than one check."""
        cp = cutout_preprocessor_factory(selection="rlagn_inclusive")

        counts = cp._count_selection_reasons(_catalogue(*self.REMOVED), flat_lcdm_cosmo)

        assert list(counts.items()) == [
            ("no luminosity, or no redshift above 0.01", 4),
            ("missing WISE magnitudes", 3),
            ("total flux of 1.1 mJy or below", 1),
            ("classified as SFG", 5),
            ("classified as RQQ", 2),
        ]

    @pytest.mark.parametrize("selection, num_removed", [("rlagn_inclusive", 15), ("rlagn_exclusive", 16),
                                                        ("non_contaminant", 7)])
    def test_counts_add_up_to_the_sources_the_selection_removes(self, cutout_preprocessor_factory, flat_lcdm_cosmo,
                                                                selection, num_removed):
        """
        Test that under every selection each source it removes has a reason. The catalogue has an RLAGN, which every
        selection keeps, and an SFG without a W3 magnitude error, which only the exclusive one removes.
        """
        cp = cutout_preprocessor_factory(selection=selection)
        cat = _catalogue({}, {**self.SFG, 'magerr_w3': np.nan}, *self.REMOVED)
        kept = cp._select_sources(cat['mag_w1'], cat['mag_w2'], cat['mag_w3'], cat['magerr_w3'], cat['L_144'],
                                  cat['z_best'], cat['Total_flux'] / 1000, flat_lcdm_cosmo)

        counts = cp._count_selection_reasons(cat[~kept], flat_lcdm_cosmo)

        assert (~kept).sum() == num_removed
        assert sum(counts.values()) == num_removed

    def test_no_sources_removed_gives_a_zero_for_every_reason(self, cutout_preprocessor_factory, flat_lcdm_cosmo):
        """Test that a selection that removes nothing is summarised rather than crashing on an empty catalogue."""
        counts = cutout_preprocessor_factory()._count_selection_reasons(_catalogue({})[:0], flat_lcdm_cosmo)
        assert list(counts.values()) == [0] * 5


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

    @pytest.mark.parametrize("drops", [dict(drop_foreign_contaminated=True, drop_cropped=False),
                                       dict(drop_foreign_contaminated=False, drop_cropped=True)])
    def test_passes_the_foreign_sigma_threshold_when_either_drop_is_enabled(self, cutout_preprocessor_factory,
                                                                           monkeypatch, drops):
        """Test that the catalogue flags are computed with the settings' foreign threshold if either drop is enabled."""
        cp = cutout_preprocessor_factory(foreign_sigma_threshold=3.0, **drops)
        thresholds = []
        fake = pd.DataFrame({"foreign_contaminant": [False], "cropped": [False]})
        monkeypatch.setattr(cutout_quality, "compute_from_catalogues",
                            lambda sigma_threshold: thresholds.append(sigma_threshold) or fake)
        cp._compute_contamination_flags(pd.DataFrame({"index": [0]}))
        assert thresholds == [3.0]

    def test_raises_when_flags_misaligned_with_dataset(self, cutout_preprocessor_factory, monkeypatch):
        """Test that a flag table of the wrong length is caught rather than silently misaligning sources."""
        cp = cutout_preprocessor_factory(drop_foreign_contaminated=True, drop_cropped=True)
        fake = pd.DataFrame({"foreign_contaminant": [True], "cropped": [False]})  # only 1 row
        monkeypatch.setattr(cutout_quality, "compute_from_catalogues", lambda *a, **k: fake)
        dataset = pd.DataFrame({"index": [0, 1, 2]})  # 3 rows
        with pytest.raises(AssertionError):
            cp._compute_contamination_flags(dataset)


class TestSettings:
    """Tests that a preprocessor's cuts are its dataset's frozen preprocessing settings."""

    def test_settings_are_frozen_into_the_dataset_folder(self, cutout_preprocessor_factory, preprocessing_settings):
        """Test that building a preprocessor freezes the top-level cuts into its dataset's folder, and uses them."""
        cp = cutout_preprocessor_factory("my_dataset")
        frozen = paths.dataset_dir("my_dataset") / paths.PREPROCESSING_CONFIG.name
        assert PreprocessingSettings.from_toml(frozen) == preprocessing_settings
        assert cp.settings == preprocessing_settings

    def test_a_rebuilt_dataset_keeps_its_frozen_cuts(self, cutout_preprocessor_factory, preprocessing_toml,
                                                     preprocessing_settings):
        """Test that once a dataset's cuts are frozen, changing the top-level file does not change them."""
        cutout_preprocessor_factory("my_dataset")
        changed = dataclasses.replace(preprocessing_settings, snr_threshold=10.0, selection="non_contaminant")
        preprocessing_toml.write_text(tomli_w.dumps(dataclasses.asdict(changed)), encoding="utf-8")
        assert cutout_preprocessor_factory("my_dataset").settings == preprocessing_settings
        assert cutout_preprocessor_factory("other_dataset").settings == changed


class TestOutputLocations:
    """
    Tests where CutoutPreprocessor.apply_preprocessing saves the cleaned dataset, its cuts summary and its cosmology,
    and that its cuts are the settings' thresholds. Loading the cutouts, computing the flags and writing the HDF5 file
    are monkeypatched out, so these tests check only the cuts, the locations written to and the cosmology the flags are
    given.
    """

    @staticmethod
    def _run(cp, monkeypatch, rows=None, cat_info=None):
        """
        Run apply_preprocessing on sources whose flags are given (by default one source that passes every cut), and
        whose catalogue information may be (by default they are all RLAGN); return what was saved - the path and the
        indices of the sources kept - and the cosmology the flags were computed with.
        """
        rows = rows or [{'S/N': 100.0, 'peak_flux': 1.0}]
        dataset = pd.DataFrame([{'index': i, 'pixel_values': np.ones((2, 2)), 'broken': False, 'incomplete': False,
                                 'size': 10.0, 'rlagn': True, **row} for i, row in enumerate(rows)])
        cat_info = _catalogue(*[{}] * len(rows)) if cat_info is None else cat_info
        monkeypatch.setattr(cp, "_load_initial_dataset", lambda catalogue_path: (dataset, cat_info, None))
        flag_cosmologies = []
        monkeypatch.setattr(cp, "_compute_iterative_flags",
                            lambda dataset, cat_info, cosmo: flag_cosmologies.append(cosmo))
        saved = []
        monkeypatch.setattr(du, "save_to_hdf5", lambda **kwargs: saved.append(kwargs))

        cp.apply_preprocessing()

        assert len(saved) == 1 and len(flag_cosmologies) == 1
        return saved[0], flag_cosmologies[0]

    def test_saves_the_dataset_and_its_cuts_summary_in_its_folder(self, cutout_preprocessor_factory, monkeypatch):
        """Test that the dataset is saved, with its cuts summary, at the dataset locations in paths.py."""
        cp = cutout_preprocessor_factory("my_dataset", drop_foreign_contaminated=False, drop_cropped=False)

        saved, _ = self._run(cp, monkeypatch)

        assert saved["save_path"] == paths.dataset_h5("my_dataset")
        assert paths.dataset_cuts("my_dataset").is_file()

    def test_cuts_are_the_settings_thresholds(self, cutout_preprocessor_factory, monkeypatch):
        """
        Test that the S/N and peak flux cuts are the settings' thresholds: S/N at least snr_threshold, and peak flux at
        most peak_flux_threshold, both inclusive.
        """
        cp = cutout_preprocessor_factory(snr_threshold=6.0, peak_flux_threshold=300.0,
                                         drop_foreign_contaminated=False, drop_cropped=False)
        rows = [{'S/N': 5.9, 'peak_flux': 100.0}, {'S/N': 6.0, 'peak_flux': 100.0},
                {'S/N': 8.0, 'peak_flux': 300.0}, {'S/N': 8.0, 'peak_flux': 300.1}]

        saved, _ = self._run(cp, monkeypatch, rows)

        assert list(saved["indices"]) == [1, 2]

    def test_summary_gives_the_reasons_for_the_sources_the_selection_removed(self, cutout_preprocessor_factory,
                                                                             monkeypatch):
        """
        Test that the cuts summary breaks the selection's total down by reason, leaving out a source that an earlier
        cut had already removed.
        """
        cp = cutout_preprocessor_factory("my_dataset", selection="rlagn_inclusive", snr_threshold=6.0,
                                         drop_foreign_contaminated=False, drop_cropped=False)
        passes = {'S/N': 100.0, 'peak_flux': 1.0}
        rows = [passes, {**passes, 'S/N': 1.0, 'rlagn': False}, {**passes, 'rlagn': False}, {**passes, 'rlagn': False},
                {**passes, 'rlagn': False}]
        no_redshift = {'z_best': np.nan}

        self._run(cp, monkeypatch, rows,
                  _catalogue({}, no_redshift, no_redshift, no_redshift, TestCountSelectionReasons.SFG))

        summary = paths.dataset_cuts("my_dataset").read_text(encoding="utf-8")
        assert ("Number of sources removed as low S/N: 1\n"
                "Number of sources removed by the rlagn_inclusive selection: 3\n"
                "    no luminosity, or no redshift above 0.01: 2\n"
                "    missing WISE magnitudes: 0\n"
                "    total flux of 1.1 mJy or below: 0\n"
                "    classified as SFG: 1\n"
                "    classified as RQQ: 0\n"
                "Total number of sources removed: 4\n") in summary

    def test_rebuilding_makes_the_cuts_already_frozen(self, cutout_preprocessor_factory, monkeypatch,
                                                      preprocessing_settings):
        """Test that rebuilding a dataset applies the cuts frozen in its folder, not the top-level ones."""
        frozen = dataclasses.replace(preprocessing_settings, snr_threshold=10.0, drop_foreign_contaminated=False,
                                     drop_cropped=False)
        path = paths.dataset_dir("my_dataset", create=True) / paths.PREPROCESSING_CONFIG.name
        path.write_text(tomli_w.dumps(dataclasses.asdict(frozen)), encoding="utf-8")
        cp = cutout_preprocessor_factory("my_dataset")

        saved, _ = self._run(cp, monkeypatch, [{'S/N': 7.0, 'peak_flux': 1.0}, {'S/N': 12.0, 'peak_flux': 1.0}])

        assert list(saved["indices"]) == [1]

    def test_freezes_the_cosmology_beside_the_dataset(self, cutout_preprocessor_factory, monkeypatch,
                                                      cosmology_settings, flat_lcdm_cosmo):
        """
        Test that the top-level cosmology is frozen into the dataset's folder on first use, and is the one the flags
        are computed with.
        """
        cp = cutout_preprocessor_factory("my_dataset", drop_foreign_contaminated=False, drop_cropped=False)

        _, flag_cosmology = self._run(cp, monkeypatch)

        frozen = paths.dataset_dir("my_dataset") / paths.COSMOLOGY_CONFIG.name
        assert CosmologySettings.from_toml(frozen) == cosmology_settings
        assert flag_cosmology == flat_lcdm_cosmo

    def test_flags_use_the_cosmology_already_frozen_beside_the_dataset(self, cutout_preprocessor_factory, monkeypatch,
                                                                         workspace):
        """
        Test that rebuilding a dataset computes its flags with the cosmology frozen in its folder, not the top-level
        one.
        """
        frozen_settings = CosmologySettings(h=0.5, Tcmb0=0.0, Om0=0.25, alpha=0.8)
        frozen = paths.dataset_dir("my_dataset", create=True) / paths.COSMOLOGY_CONFIG.name
        frozen.write_text(tomli_w.dumps(dataclasses.asdict(frozen_settings)), encoding="utf-8")
        cp = cutout_preprocessor_factory("my_dataset", drop_foreign_contaminated=False, drop_cropped=False)

        _, flag_cosmology = self._run(cp, monkeypatch)

        assert flag_cosmology == frozen_settings.to_astropy()


class TestCommandLine:
    """Tests for the command line: the dataset to build, and how to compute its flags."""

    def test_dataset_is_required(self):
        """Test that the dataset to build must be named."""
        with pytest.raises(SystemExit):
            _build_argument_parser().parse_args([])

    @pytest.mark.parametrize("argv, vectorised", [(["--dataset", "d"], False),
                                                  (["--dataset", "d", "--vectorised"], True)])
    def test_dataset_and_vectorised_are_parsed(self, argv, vectorised):
        """Test that the dataset name is parsed, and that flags are computed one by one unless --vectorised is given."""
        assert _build_argument_parser().parse_args(argv) == argparse.Namespace(dataset="d", vectorised=vectorised)

    @pytest.mark.parametrize("cut", [["--snr-threshold", "3"], ["--exclusive"], ["--keep-cropped"],
                                     ["--output-file-path", "x.h5"]])
    def test_cuts_are_not_given_on_the_command_line(self, cut):
        """Test that the cuts and the output file are not command-line options: they come from the dataset's folder."""
        with pytest.raises(SystemExit):
            _build_argument_parser().parse_args(["--dataset", "d", *cut])
