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
