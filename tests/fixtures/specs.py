"""Declarative specifications for the test projects.

Only data lives here: which STEP file a case uses, which faces are tagged (by
entity number as the coordinate table of tagging/pick.py lists them, with the
centroid that entity must have, so a changed STEP file or a changed number is
refused loudly), and the run settings. Nothing in this module knows how a
project is laid out on disk; tests/_project_builder.py does.
"""

STEP_FILES = {
    "beam": "beam_400x20x20.step",
    "plate": "le10_plate.step",
    "symmetric_beam": "symmetric_beam_200x20x20.step",
    "frame": "frame.step",
}

# Tags: NAME -> {"kind": "face", "entity": <number in the pick table>, "centroid": [x, y, z] mm}
CASES = {
    "beam": {
        "step": "beam",
        "tags": {
            "FIXED_END": {"kind": "face", "entity": 1, "centroid": [0.0, 10.0, 10.0]},
            "LOAD_FACE": {"kind": "face", "entity": 2, "centroid": [400.0, 10.0, 10.0]},
        },
    },
}

# Run settings, in the vocabulary of tagging.setup_run.render_config().
BEAM_FIXED = [{"target": "FIXED_END", "dof": [1, 2, 3]}]
BEAM_LOAD = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -500.0, 0.0]}]

# Hand-edited run configurations, kept verbatim: the tests of tagging/config_patch.py
# patch these texts in place, so the exact layout of a file that was written by the
# guided setup and then edited by hand (comments, a hand-added VALIDATION block, the
# retired ELEMENT_SIZE line) is part of what they exercise.
LARGE_DEFLECTION_RUN_TEXT = '"""\ngeometric_nonlinearity - 3\n\nWritten by the guided setup. This is an ordinary configuration file:\nedit it directly whenever that is quicker than answering questions again.\n\nUnits are mm-N-MPa-t throughout - lengths in mm, forces in N,\nstresses and pressures in MPa.\n"""\n\nMATERIAL = "benchmark_soft"\n\nCONSTRAINTS = [\n    {"target": "FIXED", "dof": [1, 2, 3]},  # fully fixed\n]\n"""Degrees of freedom 1, 2 and 3 are movement along x, y and z. Solid\nelements have no rotation, so a full clamp is all three."""\n\nLOADS = [\n    {"target": "LOAD", "type": "force", "vector": [0, -250, 0]},  # 250 N along -y\n]\n\nANALYSIS = {"nlgeom": True, "max_increments": 100}\n"""Large deflection (geometric nonlinearity): the solver accounts for\nthe part\'s changing shape as it deforms, instead of assuming\ndisplacements stay small. Not yet supported together with an offset\n(eccentric) force load, a pressure load, or a symmetry plane - the run\nis refused rather than risk an unvalidated combination."""\n\n# VALIDATION is optional. It compares the result against a known answer and\n# fails the run if they disagree. There is no known answer for a real part,\n# so it is absent here - see the bundled example projects for how it is used.\n\n# ANALYSIS (above) switches on large deflection for this run. Absent,\n# it means the standard, geometrically linear analysis - see\n# solving/analysis_options.py.\n\nVALIDATION = {\n    "case": "cantilever_large_deflection",\n    "target": "LOAD",\n    "direction": 1,\n    "force": -250,\n    "length": 400.0,\n    "width": 20.0,\n    "height": 20.0,\n}\n'

LINEAR_BEAM_RUN_TEXT = '"""\nbeam_cantilever - my_first_run\n\nWritten by the guided setup. This is an ordinary configuration file:\nedit it directly whenever that is quicker than answering questions again.\n\nUnits are mm-N-MPa-t throughout - lengths in mm, forces in N,\nstresses and pressures in MPa.\n"""\n\nMATERIAL = "ss304"\n\nELEMENT_SIZE = 5\n"""Target element edge length in mm. Smaller means a finer mesh and a\nlonger solve. If a result changes when this is reduced, the mesh was too\ncoarse to trust."""\n\nCONSTRAINTS = [\n    {"target": "FIXED_END", "dof": [1, 2, 3]},  # fully fixed\n]\n"""Degrees of freedom 1, 2 and 3 are movement along x, y and z. Solid\nelements have no rotation, so a full clamp is all three."""\n\nLOADS = [\n    {"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0]},  # 500 N along -y\n]\n\n# VALIDATION is optional. It compares the result against a known answer and\n# fails the run if they disagree. There is no known answer for a real part,\n# so it is absent here - see the bundled example projects for how it is used.\n'
