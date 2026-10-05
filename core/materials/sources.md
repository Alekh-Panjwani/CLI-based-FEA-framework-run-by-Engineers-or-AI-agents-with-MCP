# Material Property Sources

Every value in `library/` is recorded here with its source, the date it was
entered, and the material condition it applies to. This is cheap to maintain now
and expensive to reconstruct later if a result ever needs to be defended.

**Unit system for all entries: `mm-N-MPa-t`.**

| Quantity | Unit |
|---|---|
| Young's modulus | MPa (N/mm²) |
| Density | t/mm³ |
| Strength | MPa |

---

## ss304 — Stainless Steel AISI 304, annealed

| Property | Value | Notes |
|---|---|---|
| Young's modulus | 193 000 MPa | 193 GPa, room temperature |
| Poisson's ratio | 0.29 | |
| Density | 7.9 × 10⁻⁹ t/mm³ | 7 900 kg/m³ |
| Yield strength (0.2% offset) | 215 MPa | Annealed condition |
| Ultimate tensile strength | 505 MPa | Annealed condition |

**Condition:** Annealed. Cold-worked 304 has substantially higher yield strength
(often 2–3× the annealed value) with essentially unchanged elastic modulus. If a
cold-worked condition is ever modelled, add it as a separate library entry
(`ss304_cw.json`) rather than editing this one.

**Source status:** ⚠️ **PROVISIONAL — REQUIRES CONFIRMATION BEFORE ANY RESULT IS
RELIED ON.**

These are widely quoted nominal room-temperature values for annealed AISI 304
and are appropriate for pipeline commissioning and for the analytical validation
case, where the same modulus appears on both sides of the comparison and
therefore cancels. They have **not** been transcribed from a primary reference.

**Action required:** confirm each value against a primary source — ASM Handbook
Volume 1, an equivalent materials handbook, or a supplier datasheet for the
specific stock being modelled — and replace this block with the confirmed
figures, the full citation, and the date of transcription.

**Entered:** 2026-09-10, during initial pipeline construction.

---

## Adding a new material

1. Create `library/<name>.json` with the same field set. `name` must match the
   filename and `unit_system` must be `mm-N-MPa-t`, or the loader will refuse it.
2. Add a section to this file recording source, date, and condition.
3. No code changes are required — the loader discovers files automatically.

---

## le10_steel — NAFEMS LE10 benchmark material

| Property | Value | Notes |
|---|---|---|
| Young's modulus | 210 000 MPa | 210 GPa, specified by the benchmark |
| Poisson's ratio | 0.3 | Specified by the benchmark |
| Density | 7.8 × 10⁻⁹ t/mm³ | 7 800 kg/m³, not used by a linear-static solve |

**These are specified values, not measured ones.** They define the benchmark
problem; they are not a claim about any real steel. Published in GPa and
converted once here by a factor of 1000.

**Source:** Test LE10, NAFEMS Publication TNSB Rev. 3, "The Standard NAFEMS
Benchmarks", October 1990. Values cross-checked against the Abaqus verification
manual entry for LE10 and the Altair OptiStruct verification problem OS-V 0060,
which agree.

**Do not use this entry for engineering analysis of a real part.** It exists so
the benchmark is reproduced exactly as defined. A real analysis needs a material
whose properties trace to a handbook or supplier datasheet.

**Entered:** 2026-09-11, when the LE10 validation case was added.

---

## benchmark_soft — BENCHMARK-ONLY soft elastic material

| Property | Value | Notes |
|---|---|---|
| Young's modulus | 1 000 MPa | Deliberately low - see below |
| Poisson's ratio | 0.0 | Chosen to simplify the closed-form elastica comparison |
| Density | 1.0 × 10⁻⁹ t/mm³ | Not used by a static solve |
| Yield strength | 100 MPa | Notional - chosen only so the material stays elastic |

**This is not a real engineering material.** The low modulus is deliberate: it
makes a slender beam of ordinary, modest dimensions deflect far enough to
exercise genuine geometric nonlinearity (large rotation, shortening) while the
stresses involved stay comfortably within the material's own (also notional)
elastic range - so the same benchmark proves the large-deflection KINEMATICS
without separately needing to worry about yielding.

**Do not use this entry for engineering analysis of a real part, under any
circumstances.** It exists solely so the large-deflection validation case
(`cantilever_large_deflection`) has a material that makes the elastica's
nonlinear regime reachable with a simple beam geometry.

**Source:** Invented for benchmark purposes - not derived from any real
material, handbook, or datasheet.

**Entered:** 2026-10-03, when the geometrically nonlinear static (v1)
capability and its own large-deflection validation case were added.

---

## benchmark_plastic — BENCHMARK-ONLY bilinear elastic-plastic material

| Property | Value | Notes |
|---|---|---|
| Young's modulus | 21 000 MPa | Specified by the benchmark |
| Poisson's ratio | 0.3 | Specified by the benchmark |
| Density | 7.8 × 10⁻⁹ t/mm³ | Not used by a static solve |
| Yield strength (initial) | 24 MPa | Specified; equals the first curve point |
| Tangent modulus | 4 200 MPa | Specified; gives the plastic slope below |
| Plastic slope H | 5 250 MPa | H = E·Et/(E − Et) = 21000·4200/16800 |

Hardening curve (true stress against equivalent plastic logarithmic strain):
(0, 24), (0.01, 76.5), (0.02, 129.0), (0.05, 286.5) MPa. Each point is
24 + 5250 × strain.

**This is not a real engineering material.** The values define a benchmark
problem; they are not a claim about any real steel. The curve is a bilinear
material written out as a four-point table so that the pipeline's multilinear
solver path is what gets tested. Past the last point CalculiX holds the stress
constant (observed on CalculiX 2.23), so the curve is only meaningful up to a
plastic strain of 0.05; the results side flags any result beyond it.

**Do not use this entry for engineering analysis of a real part, under any
circumstances.**

**Source:** the NAFEMS R0049 PL-5 benchmark values (E, nu, yield, tangent
modulus) as recorded in this project's plasticity design record, which cites
the Ansys verification manual's reproduction of that benchmark. They were NOT
transcribed from the NAFEMS publication itself in this pipeline; confirm
against it before citing them externally.

**Entered:** 2026-10-03, when the plasticity solver side was added.

## benchmark_perfect_plastic — BENCHMARK-ONLY perfectly plastic material

| Property | Value | Notes |
|---|---|---|
| Young's modulus | 21 000 MPa | Same as benchmark_plastic |
| Poisson's ratio | 0.3 | Same as benchmark_plastic |
| Density | 7.8 × 10⁻⁹ t/mm³ | Not used by a static solve |
| Yield strength (initial) | 24 MPa | Equals the curve's only point |

Hardening curve (true stress against equivalent plastic logarithmic strain):
a single point, (0, 24) MPa - perfectly plastic, no hardening slope.

**This is not a real engineering material.** Same values as benchmark_plastic
at the first curve point, reduced to one point so the pipeline's PERFECTLY
PLASTIC path (a one-point curve, 06_LOCKED_DECISIONS.txt / material_loader.py)
is exercised by a real benchmark: the cantilever perfect-plasticity benchmark
(plasticity_cantilever), where a one-point curve lets the elastic-plastic
boundary be computed in closed form (My, Mp = 1.5 My) without a hardening
slope to carry through the beam-theory derivation.

**Do not use this entry for engineering analysis of a real part, under any
circumstances.**

**Source:** same values as benchmark_plastic (E, nu, yield), reduced to a
single curve point - not independently derived.

**Entered:** 2026-10-04, when the plasticity_cantilever benchmark (decision
D11) was added.

---

## benchmark_plastic_finite_strain — BENCHMARK-ONLY finite-strain elastic-plastic material

| Property | Value | Notes |
|---|---|---|
| Young's modulus | 21 000 MPa | Same as benchmark_plastic |
| Poisson's ratio | 0.3 | Same as benchmark_plastic |
| Density | 7.8 × 10⁻⁹ t/mm³ | Same as benchmark_plastic, not used by a static solve |
| Yield strength (initial) | 24 MPa | Equals the first curve point |
| Plastic slope H | 5 250 MPa | Same slope as benchmark_plastic: stress = 24 + 5250 × plastic strain |

Hardening curve (true stress against equivalent plastic logarithmic strain):
(0, 24), (0.01, 76.5), (0.02, 129.0), (0.05, 286.5), (0.10, 549.0),
(0.20, 1074.0), (0.30, 1599.0), (0.40, 2124.0) MPa. Each point is
24 + 5250 × strain, the same uniform slope as benchmark_plastic, extended out
to a plastic strain of 0.40 instead of stopping at 0.05.

**This is not a real engineering material. Specified, not measured.** Same E,
nu, density and plastic slope as benchmark_plastic; the curve is extended
further (to plastic strain 0.40) so that the finite-strain bar benchmark
(plasticity_bar_finite_strain, decision D12) stays strictly inside the table
at every increment of its loading path up to an applied engineering strain of
e=0.20, with headroom beyond it, rather than running off the end of a
shorter curve the way benchmark_plastic's own 0.05 limit would for this
benchmark's loads.

**Stresses in this table are TRUE (Cauchy) stresses and strains are
LOGARITHMIC (true, equivalent) plastic strains** - this is the same
convention benchmark_plastic and benchmark_perfect_plastic already use, but it
is restated here because this material is specifically exercised with
geometric nonlinearity on (D12), where the distinction between true/Cauchy
and engineering/nominal stress-strain is no longer a formality: CalculiX's own
finite-strain plasticity formulation reads this table directly as the
true-stress/logarithmic-plastic-strain curve it is. Reading it as an
engineering stress-strain curve would be a measurable, not merely cosmetic,
error at the strains this benchmark reaches.

**Do not use this entry for engineering analysis of a real part, under any
circumstances.**

**Source:** same values as benchmark_plastic (E, nu, density, yield, plastic
slope), extended to more curve points at the same slope - not independently
derived.

**Entered:** 2026-10-05, when the plasticity_bar_finite_strain benchmark
(decision D12) was added.
