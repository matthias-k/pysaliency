import numpy as np
import pytest
from imageio import imwrite
from tests.datasets.utils import assert_fixation_trains_equal, assert_fixations_equal, assert_scanpath_fixations_equal

import pysaliency
from pysaliency.datasets import clip_out_of_stimulus_fixations


@pytest.fixture
def file_stimuli_with_attributes(tmpdir):
    filenames = []
    for i in range(3):
        filename = tmpdir.join('stimulus_{:04d}.png'.format(i))
        imwrite(str(filename), np.random.randint(low=0, high=255, size=(100, 100, 3), dtype=np.uint8))
        filenames.append(str(filename))

    for sub_directory_index in range(3):
        sub_directory = tmpdir.join('sub_directory_{:04d}'.format(sub_directory_index))
        sub_directory.mkdir()
        for i in range(5):
            filename = sub_directory.join('stimulus_{:04d}.png'.format(i))
            imwrite(str(filename), np.random.randint(low=0, high=255, size=(100, 100, 3), dtype=np.uint8))
            filenames.append(str(filename))
    attributes = {
        'dva': list(range(len(filenames))),
        'other_stuff': np.random.randn(len(filenames)),
        'some_strings': list('abcdefghijklmnopqr'),
    }
    return pysaliency.FileStimuli(filenames=filenames, attributes=attributes)


@pytest.fixture
def scanpath_fixations() -> pysaliency.ScanpathFixations:
    xs_trains = [
        [0, 1, 2],
        [2, 2],
        [1, 5, 3]]
    ys_trains = [
        [10, 11, 12],
        [12, 12],
        [21, 25, 33]]
    ts_trains = [
        [0, 200, 600],
        [100, 400],
        [50, 500, 900]]
    ns = [0, 0, 1]
    subject = [0, 1, 1]
    tasks = [0, 1, 0]
    multi_dim_attribute = [[0.0, 1],[2, 3], [4, 5.5]]
    durations_train = [
        [42, 25, 100],
        [99, 98],
        [200, 150, 120]
    ]
    scanpaths = pysaliency.Scanpaths(
        xs=xs_trains,
        ys=ys_trains,
        n=ns,
        scanpath_attributes={
            'task': tasks,
            'multi_dim_attribute': multi_dim_attribute,
            'subject': subject,
        },
        fixation_attributes={'durations': durations_train, 'ts': ts_trains},
        attribute_mapping={'durations': 'duration', 'ts': 't'},
    )

    return pysaliency.ScanpathFixations(scanpaths=scanpaths)


@pytest.fixture
def fixation_trains():
    xs_trains = [
        [0, 1, 2],
        [2, 2],
        [1, 5, 3]]
    ys_trains = [
        [10, 11, 12],
        [12, 12],
        [21, 25, 33]]
    ts_trains = [
        [0, 200, 600],
        [100, 400],
        [50, 500, 900]]
    ns = [0, 0, 1]
    subjects = [0, 1, 1]
    tasks = [0, 1, 0]
    multi_dim_attribute = [[0.0, 1],[2, 3], [4, 5.5]]
    durations_train = [
        [42, 25, 100],
        [99, 98],
        [200, 150, 120]
    ]
    some_attribute = np.arange(len(sum(xs_trains, [])))
    return pysaliency.FixationTrains.from_fixation_trains(
        xs_trains,
        ys_trains,
        ts_trains,
        ns,
        subjects,
        attributes={'some_attribute': some_attribute},
        scanpath_attributes={
            'task': tasks,
            'multi_dim_attribute': multi_dim_attribute
        },
        scanpath_fixation_attributes={'durations': durations_train},
        scanpath_attribute_mapping={'durations': 'duration'},
    )


@pytest.mark.parametrize('stimulus_indices,scanpath_indices,fixation_indices', [
    ([0, 1], [0, 1, 2], [0, 1, 2, 3, 4, 5, 6, 7]),
    ([0], [0, 1], [0, 1, 2, 3, 4]),
    ([1], [2], [5, 6, 7]),
])
def test_create_subset_scanpath_fixations(file_stimuli_with_attributes, scanpath_fixations, stimulus_indices, scanpath_indices, fixation_indices):
    sub_stimuli, sub_fixations = pysaliency.datasets.create_subset(file_stimuli_with_attributes, scanpath_fixations, stimulus_indices)

    expected_sub_fixations = scanpath_fixations.filter_scanpaths(scanpath_indices).copy()
    expected_scanpath_n = np.array([stimulus_indices.index(n) for n in expected_sub_fixations.scanpaths.n])
    expected_sub_fixations.scanpaths.n = expected_scanpath_n
    expected_fixation_n = np.array([stimulus_indices.index(n) for n in expected_sub_fixations.n])
    expected_sub_fixations.n = expected_fixation_n

    assert_scanpath_fixations_equal(sub_fixations, expected_sub_fixations)


@pytest.mark.parametrize('stimulus_indices,scanpath_indices,fixation_indices', [
    ([0, 1], [0, 1, 2], [0, 1, 2, 3, 4, 5, 6, 7]),
    ([0], [0, 1], [0, 1, 2, 3, 4]),
    ([1], [2], [5, 6, 7]),
])
def test_create_subset_fixation_trains(file_stimuli_with_attributes, fixation_trains, stimulus_indices, scanpath_indices, fixation_indices):
    sub_stimuli, sub_fixations = pysaliency.datasets.create_subset(file_stimuli_with_attributes, fixation_trains, stimulus_indices)

    expected_sub_fixations= fixation_trains.filter_scanpaths(scanpath_indices).copy()
    expected_scanpath_n = np.array([stimulus_indices.index(n) for n in expected_sub_fixations.scanpaths.n])
    expected_sub_fixations.scanpaths.n = expected_scanpath_n
    expected_fixation_n = np.array([stimulus_indices.index(n) for n in expected_sub_fixations.n])
    expected_sub_fixations.n = expected_fixation_n

    assert_fixation_trains_equal(sub_fixations, expected_sub_fixations)


@pytest.mark.parametrize('stimulus_indices,scanpath_indices,fixation_indices', [
    ([0, 1], [0, 1, 2], [0, 1, 2, 3, 4, 5, 6, 7]),
    ([0], [0, 1], [0, 1, 2, 3, 4]),
    ([1], [2], [5, 6, 7]),
])
def test_create_subset_fixations(file_stimuli_with_attributes, fixation_trains, stimulus_indices, scanpath_indices, fixation_indices):
    fixations = fixation_trains[:]
    sub_stimuli, sub_fixations = pysaliency.datasets.create_subset(file_stimuli_with_attributes, fixations, stimulus_indices)

    expected_sub_fixations= fixations[fixation_indices].copy()
    expected_fixation_n = np.array([stimulus_indices.index(n) for n in expected_sub_fixations.n])
    expected_sub_fixations.n = expected_fixation_n
    assert not isinstance(sub_fixations, pysaliency.FixationTrains)
    assert_fixations_equal(sub_fixations, expected_sub_fixations)


def test_create_subset_numpy_indices(file_stimuli_with_attributes, fixation_trains):
    stimulus_indices = np.array([0, 3])

    sub_stimuli, sub_fixations = pysaliency.datasets.create_subset(file_stimuli_with_attributes, fixation_trains, stimulus_indices)

    assert isinstance(sub_fixations, pysaliency.FixationTrains)
    assert len(sub_stimuli) == 2
    np.testing.assert_array_equal(sub_fixations.x, fixation_trains.x[np.isin(fixation_trains.n, stimulus_indices)])


def test_create_subset_numpy_mask(file_stimuli_with_attributes, fixation_trains):
    print(len(file_stimuli_with_attributes))
    stimulus_indices = np.zeros(len(file_stimuli_with_attributes), dtype=bool)
    stimulus_indices[0] = True
    stimulus_indices[2] = True

    sub_stimuli, sub_fixations = pysaliency.datasets.create_subset(file_stimuli_with_attributes, fixation_trains, stimulus_indices)

    assert isinstance(sub_fixations, pysaliency.FixationTrains)
    assert len(sub_stimuli) == 2
    np.testing.assert_array_equal(sub_fixations.x, fixation_trains.x[np.isin(fixation_trains.n, [0, 2])])


def test_concatenate_datasets_with_scanpath_fixations(file_stimuli_with_attributes, scanpath_fixations):
    stimuli1 = file_stimuli_with_attributes
    stimuli2 = file_stimuli_with_attributes

    fixations1 = scanpath_fixations
    fixations2 = scanpath_fixations

    stimuli_list = [stimuli1, stimuli2]
    fixations_list = [fixations1, fixations2]

    concatenated_stimuli, concatenated_fixations = pysaliency.datasets.concatenate_datasets(stimuli_list, fixations_list)

    modified_fixations2 = fixations2.copy()
    modified_fixations2.n += len(stimuli1)
    modified_fixations2.scanpaths.n += len(stimuli1)

    expected_fixations = pysaliency.datasets.concatenate_fixations([fixations1, modified_fixations2])


    assert len(concatenated_stimuli) == len(stimuli1) + len(stimuli2)

    assert_scanpath_fixations_equal(concatenated_fixations, expected_fixations)


def test_concatenate_datasets_with_fixation_trains(file_stimuli_with_attributes, fixation_trains):
    stimuli1 = file_stimuli_with_attributes
    stimuli2 = file_stimuli_with_attributes

    fixations1 = fixation_trains
    fixations2 = fixation_trains

    stimuli_list = [stimuli1, stimuli2]
    fixations_list = [fixations1, fixations2]

    concatenated_stimuli, concatenated_fixations = pysaliency.datasets.concatenate_datasets(stimuli_list, fixations_list)

    modified_fixations2 = fixations2.copy()
    modified_fixations2.n += len(stimuli1)
    modified_fixations2.scanpaths.n += len(stimuli1)

    expected_fixations = pysaliency.datasets.concatenate_fixations([fixations1, modified_fixations2])


    assert len(concatenated_stimuli) == len(stimuli1) + len(stimuli2)

    assert_fixation_trains_equal(concatenated_fixations, expected_fixations)


def test_clip_out_of_stimulus_fixations_preserves_ragged_histories():
    fixations = pysaliency.Fixations(
        x=[2.125, -6], y=[1.75, 20], t=[2, 4], n=[0, 1],
        x_hist=np.array([[-2, 10], [3, np.nan]]),
        y_hist=np.array([[4, -1], [-5, np.nan]]),
        t_hist=np.array([[0, 1.5], [3, np.nan]]),
        subject=[2, 4], attributes={'weight': np.array([11, 17])},
    )
    original = fixations.copy()
    stimuli = pysaliency.Stimuli([np.zeros((4, 5)), np.zeros((9, 3))])

    result = clip_out_of_stimulus_fixations(fixations, stimuli=stimuli)

    expected = pysaliency.Fixations(
        x=[2.125, 0], y=[1.75, 8.99], t=[2, 4], n=[0, 1],
        x_hist=np.array([[0, 4.99], [2.99, np.nan]]),
        y_hist=np.array([[3.99, 0], [0, np.nan]]),
        t_hist=np.array([[0, 1.5], [3, np.nan]]),
        subject=[2, 4], attributes={'weight': np.array([11, 17])},
    )
    assert_fixations_equal(result, expected)
    assert_fixations_equal(fixations, original)


def test_clip_out_of_stimulus_fixations_without_history():
    fixations = pysaliency.Fixations.FixationsWithoutHistory([-2, 3], [1, 20], [0, 1], [0, 0])
    result = clip_out_of_stimulus_fixations(fixations, width=5, height=4)
    expected = pysaliency.Fixations.FixationsWithoutHistory([0, 3], [1, 3.99], [0, 1], [0, 0])
    assert_fixations_equal(result, expected)


@pytest.mark.parametrize('as_trains', [False, True], ids=['scanpaths', 'fixation-trains'])
@pytest.mark.parametrize('use_stimulus_sizes', [False, True], ids=['fixed-bounds', 'stimulus-sizes'])
def test_clip_out_of_stimulus_fixations_preserves_scanpaths(as_trains, use_stimulus_sizes):
    def make_fixations(xs, ys):
        scanpaths = pysaliency.Scanpaths(
            xs=xs, ys=ys, n=[0, 1],
            scanpath_attributes={'subject': [2, 4], 'trial': [11, 17]},
            fixation_attributes={'ts': [[0, 1.5, 2], [3, 4]], 'durations': [[12, 32, 18], [11, 9]]},
            attribute_mapping={'durations': 'duration'},
        )
        if as_trains:
            return pysaliency.FixationTrains.from_scanpaths(scanpaths, attributes={'weight': np.arange(5)})
        return pysaliency.ScanpathFixations(scanpaths)

    raw_xs = [[-2, 10, 2.125], [3, -6]]
    raw_ys = [[4, -1, 1.75], [-5, 20]]
    fixations = make_fixations(raw_xs, raw_ys)

    if use_stimulus_sizes:
        stimuli = pysaliency.Stimuli([np.zeros((4, 5)), np.zeros((9, 3))])
        result = clip_out_of_stimulus_fixations(fixations, stimuli=stimuli)
        expected = make_fixations([[0, 4.99, 2.125], [2.99, 0]], [[3.99, 0, 1.75], [0, 8.99]])
    else:
        result = clip_out_of_stimulus_fixations(fixations, width=6, height=8)
        expected = make_fixations([[0, 5.99, 2.125], [3, 0]], [[4, 0, 1.75], [0, 7.99]])

    assert type(result) is type(fixations)
    compare = assert_fixation_trains_equal if as_trains else assert_scanpath_fixations_equal
    compare(result, expected)
    compare(fixations, make_fixations(raw_xs, raw_ys))
