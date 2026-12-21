from typing import Dict, List, Optional, Union

import numpy as np

from ..hdf5 import read_hdf5 as _read_hdf5
from ..utils.variable_length_array import VariableLengthArray
from .fixations import Fixations, FixationTrains, ScanpathFixations, scanpaths_from_fixations
from .scanpaths import Scanpaths, concatenate_scanpaths
from .stimuli import FileStimuli, ObjectStimuli, Stimuli, StimuliStimulus, Stimulus, as_stimulus, check_prediction_shape, get_image_hash
from .utils import concatenate_attributes, get_merged_attribute_list


def read_hdf5(source, **kwargs):
    return _read_hdf5(source, _expected_kind='dataset', **kwargs)


def create_subset(stimuli, fixations, stimuli_indices):
    """Create subset of stimuli and fixations using only stimuli
    with given indices.
    """
    if isinstance(stimuli_indices, np.ndarray) and stimuli_indices.dtype == bool:
        if len(stimuli_indices) != len(stimuli):
            raise ValueError("length of mask doesn't match stimuli")
        stimuli_indices = np.nonzero(stimuli_indices)[0]

    new_stimuli = stimuli[stimuli_indices]
    if isinstance(fixations, FixationTrains):
        scanpath_inds = np.isin(fixations.scanpaths.n, stimuli_indices)

        index_list = list(stimuli_indices)
        new_pos = {i: index_list.index(i) for i in index_list}

        new_image_indices = [new_pos[i] for i in fixations.scanpaths.n[scanpath_inds]]

        new_fixations = fixations.filter_scanpaths(scanpath_inds)
        new_fixations.scanpaths.n = np.array(new_image_indices)

        new_fixation_ns = [new_pos[i] for i in new_fixations.n]
        new_fixations.n = np.array(new_fixation_ns)

    elif isinstance(fixations, ScanpathFixations):
        scanpath_inds = np.isin(fixations.scanpaths.n, stimuli_indices)

        index_list = list(stimuli_indices)
        new_pos = {i: index_list.index(i) for i in index_list}

        new_image_indices = [new_pos[i] for i in fixations.scanpaths.n[scanpath_inds]]

        new_scanpaths = fixations.scanpaths[scanpath_inds]
        new_scanpaths.n = np.array(new_image_indices)

        new_fixations = ScanpathFixations(
            scanpaths=new_scanpaths,
        )

    else:
        scanpath_inds = np.isin(fixations.n, stimuli_indices)
        new_fixations = fixations[scanpath_inds]

        index_list = list(stimuli_indices)
        new_pos = {i: index_list.index(i) for i in index_list}
        new_fixation_ns = [new_pos[i] for i in new_fixations.n]
        new_fixations.n = np.array(new_fixation_ns)

    return new_stimuli, new_fixations


def concatenate_stimuli(stimuli):
    attributes = {}
    for key in get_merged_attribute_list([list(s.attributes.keys()) for s in stimuli]):
        attributes[key] = concatenate_attributes(s.attributes[key] for s in stimuli)

    if all(isinstance(s, FileStimuli) for s in stimuli):
        return FileStimuli(sum([s.filenames for s in stimuli], []), attributes=attributes)
    else:
        return ObjectStimuli(sum([s.stimulus_objects for s in stimuli], []), attributes=attributes)


def concatenate_fixations(fixations):
    if all(isinstance(f, FixationTrains) for f in fixations):
        return FixationTrains.concatenate(fixations)
    elif all(isinstance(f, ScanpathFixations) for f in fixations):
        return ScanpathFixations.concatenate(fixations)
    else:
        return Fixations.concatenate(fixations)


def concatenate_datasets(stimuli, fixations):
    """Concatenate multiple Stimuli instances with associated fixations"""

    stimuli = list(stimuli)
    fixations = list(fixations)
    assert len(stimuli) == len(fixations)
    if len(stimuli) == 1:
        return stimuli[0], fixations[0]

    for i in range(len(fixations)):
        offset = sum(len(s) for s in stimuli[:i])
        f = fixations[i].copy()
        f.n += offset
        if isinstance(f, ScanpathFixations):
            f.scanpaths.n += offset
        fixations[i] = f

    return concatenate_stimuli(stimuli), concatenate_fixations(fixations)


def remove_out_of_stimulus_fixations(stimuli, fixations):
    """ Return all fixations which do not occour outside the stimulus
    """
    widths = np.array([s[1] for s in stimuli.sizes])
    heights = np.array([s[0] for s in stimuli.sizes])

    inds = ((fixations.x >= 0) & (fixations.y >= 0) &
            (fixations.x < widths[fixations.n]) &
            (fixations.y < heights[fixations.n])
            )
    return fixations[inds]


def _clip_ragged_coordinates(coordinates, maximum):
    if isinstance(maximum, np.ndarray):
        maximum = maximum[:, np.newaxis]
    return VariableLengthArray(
        np.clip(coordinates._data, a_min=0, a_max=maximum),
        coordinates.lengths,
    )


def clip_out_of_stimulus_fixations(fixations, stimuli=None, width=None, height=None):
    """Return a copy with fixation coordinates clipped to their stimulus bounds."""
    if stimuli is None and (width is None or height is None):
        raise ValueError("You have to provide either stimuli or width and height")

    scanpaths = fixations.scanpaths if isinstance(fixations, ScanpathFixations) else None
    if stimuli is not None:
        n = scanpaths.n if scanpaths is not None else fixations.n
        widths = np.array([s[1] for s in stimuli.sizes])
        heights = np.array([s[0] for s in stimuli.sizes])
        x_max = widths[n] - 0.01
        y_max = heights[n] - 0.01
    else:
        x_max = width - 0.01
        y_max = height - 0.01

    if scanpaths is not None:
        # Rebuild the flattened fixations and their histories from the clipped paths.
        clipped_scanpaths = scanpaths.copy()
        clipped_scanpaths.xs = _clip_ragged_coordinates(scanpaths.xs, x_max)
        clipped_scanpaths.ys = _clip_ragged_coordinates(scanpaths.ys, y_max)
        if isinstance(fixations, FixationTrains):
            # The constructor already handles subject values from the scanpaths.
            attributes = {
                name: getattr(fixations, name).copy()
                for name in fixations.non_auto_attributes
                if name != 'subject'
            }
            return FixationTrains.from_scanpaths(clipped_scanpaths, attributes=attributes)
        return ScanpathFixations(clipped_scanpaths)

    new_fixations = fixations.copy()
    new_fixations.x = np.clip(fixations.x, a_min=0, a_max=x_max)
    new_fixations.y = np.clip(fixations.y, a_min=0, a_max=y_max)
    new_fixations.x_hist = _clip_ragged_coordinates(fixations.x_hist, x_max)
    new_fixations.y_hist = _clip_ragged_coordinates(fixations.y_hist, y_max)
    return new_fixations


def calculate_nonfixation_factors(stimuli, index):
    widths = np.asarray([s[1] for s in stimuli.sizes]).astype(float)
    heights = np.asarray([s[0] for s in stimuli.sizes]).astype(float)

    x_factors = stimuli.sizes[index][1] / widths
    y_factors = stimuli.sizes[index][0] / heights

    return x_factors, y_factors


def create_nonfixations(stimuli, fixations, index, adjust_n = True, adjust_history=True):
    """Create nonfixations from fixations for given index

    stimuli of different sizes will be rescaled to match the
    target stimulus
    """

    x_factors, y_factors = calculate_nonfixation_factors(stimuli, index)

    non_fixations = fixations[fixations.n != index]
    other_ns = non_fixations.n

    non_fixations.x = non_fixations.x * x_factors[other_ns]
    non_fixations.y = non_fixations.y * y_factors[other_ns]

    if adjust_history:
        non_fixations.x_hist = non_fixations.x_hist * x_factors[other_ns][:, np.newaxis]
        non_fixations.y_hist = non_fixations.y_hist * y_factors[other_ns][:, np.newaxis]

    if adjust_n:
        non_fixations.n = np.ones(len(non_fixations.n), dtype=int)*index

    return non_fixations
