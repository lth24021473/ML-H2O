"""Estimate facade capacitance from the geometry visible to the policy."""

from __future__ import annotations

import numpy as np

try:
    from scipy.ndimage import label
except ImportError:
    label = None


_CELL_SIDE_M = 0.2
_WALL_HEIGHT_M = 3.0
_V13_AREAL_CAPACITY = 165_000.0  # J / (m² K)
_FACE_AREA = _CELL_SIDE_M * _WALL_HEIGHT_M
# Medians of the public generator distributions (log-uniform density,
# uniform specific heat). This prior is shared by all buildings.
_VOLUMETRIC_CAPACITY = (350.0 * 2400.0) ** 0.5 * (840.0 + 1000.0) / 2.0
_FULL_CELL_CAPACITY = _VOLUMETRIC_CAPACITY * _FACE_AREA * _CELL_SIDE_M


def _wall_footprint_fractions(floor: np.ndarray) -> np.ndarray:
    """Return fractions of full cell volume for an already padded floor plan."""
    north = floor[:-2, 1:-1] == 2
    south = floor[2:, 1:-1] == 2
    west = floor[1:-1, :-2] == 2
    east = floor[1:-1, 2:] == 2
    # A wall touching exterior on both sides of an axis does not have an
    # unambiguous modeled boundary volume.
    valid = (floor[1:-1, 1:-1] == 1) & ~(north & south) & ~(west & east)
    vertical = np.where(north | south, 0.5, 1.0)
    horizontal = np.where(west | east, 0.5, 1.0)
    fractions = np.zeros(floor.shape, dtype=np.float64)
    fractions[1:-1, 1:-1] = np.where(valid, vertical * horizontal, 0.0)
    return fractions


def wall_capacity(policy) -> np.ndarray:
    """Return exterior heat capacity in J/K, in V13's policy-zone order.

    The zone map supplies room labels. The physical floor plan supplies wall
    cells, so doors represented as barriers in the zone map cannot add mass.
    Each room sends the same one- and two-cell cardinal rays used for V13's
    facade area. Count each reached wall cell only once, splitting it equally
    among distinct rooms that reach it. Retain V13's prior for a room when its
    recorded facade cannot be accounted for by these physical wall rays.
    """
    exterior_area = np.asarray(policy.zone_ext_area, dtype=np.float64)
    fallback = np.maximum(1.0, exterior_area * _V13_AREAL_CAPACITY)
    floor = np.asarray(policy.metadata.get("floor_plan"))
    zone_map = np.asarray(policy.metadata.get("zone_map"))
    if label is None or floor.ndim != 2 or floor.shape != zone_map.shape or not floor.size:
        return fallback

    floor = np.pad(floor, 3, constant_values=2)
    zone_map = np.pad(zone_map, 3, constant_values=2)
    rooms, count = label(zone_map == 0)
    room_ids = np.array([zone["room_num"] for zone in policy.zones], dtype=np.intp)
    if (
        room_ids.shape != exterior_area.shape
        or count == 0
        or np.any((room_ids < 1) | (room_ids > count))
        or np.unique(room_ids).size != room_ids.size
    ):
        return fallback

    wall_volume = _wall_footprint_fractions(floor)
    rows, cols = np.nonzero(rooms)
    owners = rooms[rows, cols]
    width = floor.shape[1]
    face_count = np.zeros(count + 1, dtype=np.intp)
    associations = []

    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        row1, col1 = rows + dr, cols + dc
        row2, col2 = rows + 2 * dr, cols + 2 * dc
        row3, col3 = rows + 3 * dr, cols + 3 * dc
        wall1 = (zone_map[row1, col1] == 1) & (wall_volume[row1, col1] > 0.0)
        wall2 = (zone_map[row2, col2] == 1) & (wall_volume[row2, col2] > 0.0)
        exterior2 = (zone_map[row2, col2] == 2) & (floor[row2, col2] == 2)
        exterior3 = (zone_map[row3, col3] == 2) & (floor[row3, col3] == 2)
        through_two = wall1 & wall2 & exterior3
        exposed = (wall1 & exterior2) | through_two
        np.add.at(face_count, owners[exposed], 1)
        associations.append(
            np.column_stack((owners[exposed], row1[exposed] * width + col1[exposed]))
        )
        associations.append(
            np.column_stack((owners[through_two], row2[through_two] * width + col2[through_two]))
        )

    pairs = np.unique(np.concatenate(associations), axis=0)
    cells = pairs[:, 1]
    _, cell_indices, room_counts = np.unique(cells, return_inverse=True, return_counts=True)
    fractions = wall_volume.ravel()[cells] / room_counts[cell_indices]
    room_volume = np.bincount(pairs[:, 0], weights=fractions, minlength=count + 1)
    modeled_area = face_count[room_ids] * _FACE_AREA
    use_geometry = (modeled_area > 0.0) & np.isclose(
        modeled_area, exterior_area, rtol=0.0, atol=1e-8
    )
    return np.where(use_geometry, room_volume[room_ids] * _FULL_CELL_CAPACITY, fallback)
