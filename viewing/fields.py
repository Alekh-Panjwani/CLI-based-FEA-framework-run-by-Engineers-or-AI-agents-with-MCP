"""
Selectable result fields.

A single table, used by both the interactive viewer and the report, so the
two never offer a different list or disagree about units or how a field is
reduced to a scalar for colouring.

S_PRINCIPAL
-----------
ccx2paraview's own `calculate_principal()` (.venv/lib/.../ccx2paraview/common.py)
computes, for each node, `sorted(eigenvalues)` of the stress tensor, giving
four columns with the fixed component names ("Min", "Mid", "Max", "Worst"):

    column 0 (Min)   the smallest (most negative) principal stress
    column 1 (Mid)   the middle principal stress
    column 2 (Max)   the largest (most positive) principal stress
    column 3 (Worst) whichever of Min/Max has the larger absolute value,
                      i.e. the signed principal stress furthest from zero

This is determined with certainty by reading that source directly - it is
NOT a maximum-shear value (that would be (Max-Min)/2, which ccx2paraview
does not compute). Each column is therefore exposed as its own named,
signed field below; the norm of the four columns is never offered, since a
norm of signed principal stresses that can individually be negative is not
a physical quantity.

NAMING, CORRECTED 2026-10-03: this catalogue originally named these fields
S_1 (column 0), S_2 (column 1) and S_3 (column 2) - a plain column-index
naming that collided with the opposite, far more common engineering
convention where sigma_1 is the ALGEBRAICALLY LARGEST principal stress and
sigma_3 the smallest. The VALUES were always correct (independently
verified against numpy.linalg.eigvalsh); only the NAMES were backwards
relative to that convention. Renamed to say what the values are directly -
S_max (column 2), S_mid (column 1), S_min (column 0) - so no name/value
mismatch is possible regardless of which numbering convention a reader
expects. S_worst is unchanged (column 3).

STRAIN is out of scope: nothing requests it from the solver (see the
*EL FILE / *NODE FILE lines in a run's own .inp), so it is never present in
a .vtu and never appears in this table.

The one strain-like exception is the equivalent plastic strain (PEEQ), which a
plastic run requests on purpose. CalculiX writes it as a scalar block named
"PE" in the .frd, but ccx2paraview's own conversion writes the .vtu point-data
array under the name "PEEQ" (confirmed by inspecting a real plastic run's .vtu,
plasticity step A3b), so the catalogue entry below reads that array name, not
"PE".
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class FieldSpec:
    key: str
    label: str
    source: str
    component: int | None
    unit: str
    magnitude: bool = False
    """True if `component` is None AND the scalar shown is the vector norm
    (e.g. displacement magnitude) rather than the array being inherently
    scalar (e.g. S_Mises, ERROR)."""


FIELD_CATALOGUE: list[FieldSpec] = [
    FieldSpec("S_Mises", "Von Mises stress", "S_Mises", None, "MPa"),
    FieldSpec("S_max", "Principal stress, maximum (algebraically largest)",
              "S_Principal", 2, "MPa"),
    FieldSpec("S_mid", "Principal stress, mid", "S_Principal", 1, "MPa"),
    FieldSpec("S_min", "Principal stress, minimum (most negative)",
              "S_Principal", 0, "MPa"),
    FieldSpec("S_worst", "Principal stress, worst (signed, largest magnitude)",
              "S_Principal", 3, "MPa"),
    FieldSpec("U", "Displacement magnitude", "U", None, "mm", magnitude=True),
    FieldSpec("U_x", "Displacement X", "U", 0, "mm"),
    FieldSpec("U_y", "Displacement Y", "U", 1, "mm"),
    FieldSpec("U_z", "Displacement Z", "U", 2, "mm"),
    FieldSpec("RF", "Reaction force magnitude", "RF", None, "N", magnitude=True),
    FieldSpec("ERROR", "Solver stress error indicator", "ERROR", None, "%"),
    FieldSpec("PEEQ", "Equivalent plastic strain (dimensionless)", "PEEQ", None, ""),
]

_BY_KEY = {spec.key: spec for spec in FIELD_CATALOGUE}


def available_fields(point_data_keys) -> list[FieldSpec]:
    """
    The catalogue entries whose source array is actually present in a given
    .vtu's point data - e.g. ERROR is omitted for a run whose .frd did not
    carry it, and every S_max/S_mid/S_min/S_worst entry is omitted together
    if S_Principal itself is absent.
    """
    present = set(point_data_keys)
    return [spec for spec in FIELD_CATALOGUE if spec.source in present]


def get_field(key: str) -> FieldSpec:
    if key not in _BY_KEY:
        raise KeyError(
            f"Unknown field '{key}'. Known fields: {', '.join(_BY_KEY)}"
        )
    return _BY_KEY[key]


def extract_scalar(mesh, field: FieldSpec):
    """
    Pull the named field's scalar array out of a loaded pyvista mesh,
    following this field's own catalogue entry - a vector norm only where
    `magnitude` says so, a single signed component where `component` is
    given, or the array itself when it is already scalar.

    Returns (values, scalar_name) - scalar_name is a new point-data key
    added to `mesh` when a component or magnitude was extracted (pyvista's
    `add_mesh(scalars=...)` needs a name already present on the mesh).
    """
    import numpy as np

    if field.source not in mesh.point_data:
        raise KeyError(
            f"{field.source} is not in this file's point data. Available: "
            f"{list(mesh.point_data.keys())}"
        )
    raw = np.asarray(mesh.point_data[field.source])

    if field.magnitude:
        values = np.linalg.norm(raw, axis=1)
        scalar_name = f"{field.key} (magnitude)"
        mesh.point_data[scalar_name] = values
        return values, scalar_name

    if field.component is not None:
        values = raw[:, field.component]
        scalar_name = field.key
        mesh.point_data[scalar_name] = values
        return values, scalar_name

    if raw.ndim == 2 and raw.shape[1] == 1:
        # A scalar stored as a one-column array (e.g. plastic strain): flatten
        # it so it contours like any other scalar field.
        values = raw[:, 0]
        mesh.point_data[field.key] = values
        return values, field.key

    return raw, field.source
