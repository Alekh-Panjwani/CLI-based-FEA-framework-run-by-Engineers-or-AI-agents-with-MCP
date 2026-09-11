"""
NAFEMS LE10 - thick plate under pressure.

Test LE10 from NAFEMS Publication TNSB Rev. 3, "The Standard NAFEMS
Benchmarks", October 1990.

Quarter-symmetry model of an elliptic plate with a central elliptic hole,
600 mm thick, under 1 MPa uniform pressure on the upper surface. The target is
the direct stress sigma_yy at point D = (2000, 0, 300), for which NAFEMS
publishes -5.38 MPa.

This is the first case in the regression bed that validates stress rather than
displacement.
"""

PROJECT_NAME = "nafems_le10"

DEFAULT_ELEMENT_SIZE = 100.0
CURVATURE_ELEMENTS = 20
