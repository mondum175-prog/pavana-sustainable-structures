# PAVANA Sustainable Aerospace Structures

An openly licensed screening dataset for lightweight aluminum structures in civil aerospace. Version 0.1.0 covers idealized rectangular hollow beams, representative of the section calculations that inform early sizing of aircraft support members.

| What the release contains | Count |
| --- | ---: |
| Independently specified load and envelope cases | 65,536 |
| Cases with a feasible minimum-mass result on the declared grid | 39,994 |
| Distinct feasible geometries | 39,992 |
| Distinct feasible geometry–alloy pairs | 39,993 |
| Distinct feasible cross-section–alloy pairs when span is ignored | 35,826 |
| Distinct feasible cross-section–alloy pairs, also treating a 90° rotation as the same section | 34,287 |
| Infeasible cases retained with empty result fields | 25,542 |
| Cases where both the optimized result and the 6061 reference were feasible | 39,576 |
| Cases with lower mass than the matched 6061 reference | 13,388 |

A geometry ID is determined by span, the two outside side lengths and wall thickness. Swapping the orientation of the same section leaves the geometry ID unchanged. Loads and emissions scenarios remain separate from geometry counts. Every count is reproducible from the Parquet table and the independent verifier. The [comparison register](COMPARISON.md) lists related open datasets using their published counting units.

## How the data were generated

Each case specifies a design envelope, beam span, an unfactored static force, and a deflection threshold. The force acts in one bending plane either at the end of a cantilever or at the center of a simply supported beam. The generator evaluates 522 grid choices per case. It combines two aluminum alloys, three allowed shares each of outside width and depth, and 29 wall thicknesses from 1 to 8 mm. The selected result has minimum mass among eligible choices. The 6061-only result uses the same grid and criteria as a matched material baseline.

The analytical model uses the area and second moment of a rectangular hollow section, linear Euler–Bernoulli bending, neutral-axis transverse shear, a conservative stress interaction bound, and an ideal elastic plate buckling check. The screening factors are 1.5 on yield and plate buckling. The beam span must be at least eight times its largest outside cross-section dimension. Alloy properties are nominal screening inputs. Fatigue, damage tolerance, joint stresses, corrosion, residual stress, manufacturing tolerance, service temperatures and certification assessments are outside this model. All rows describe hypothetical cases. [MIT structural mechanics references](https://ocw.mit.edu/courses/16-20-structural-mechanics-fall-2002/pages/calendar/) · [NASA aluminum properties, Table 13](https://ntrs.nasa.gov/api/citations/19730006352/downloads/19730006352.pdf#page=78)

The three aluminum-production scenarios multiply modeled finished beam mass by 4.5, 15.1 and 22 kg CO₂e per kg of primary aluminum. They represent low, reference and high screening cases. The coefficients apply equally to both alloys. These proxies cover primary material production for the modeled mass. Part fabrication, process scrap, logistics, flight, maintenance, and end of life require their own inventory inputs. The scenarios are estimates and do not represent measured product footprints or aircraft fuel savings. [IAI primary aluminum footprint range](https://international-aluminium.org/landing/aluminium-carbon-footprint-faqs/) · [IAI 2022 reference intensity](https://international-aluminium.org/landing/as-well-as-aluminium-recycling-saving-95-of-the-energy-needed-for-primary-aluminium-production-the-recycling-process-saves-a-similar-percentage-in-greenhouse-gas-emissions/)

## Schema

| Fields | Meaning |
| --- | --- |
| `case_id`, `support` | Sequential case identifier and support/load geometry |
| `span_mm`, `max_width_mm`, `max_height_mm` | Span and outside cross-section envelope, in mm |
| `force_n`, `deflection_divisor` | Point load in N and divisor of span for maximum deflection |
| `status`, `material` | Discrete-grid feasibility and selected alloy |
| `width_mm`, `height_mm`, `wall_quarter_mm` | Selected outside geometry. Divide the last value by four for mm |
| `mass_kg`, `deflection_mm` | Predicted mass and maximum elastic bending deflection |
| `bending_mpa`, `neutral_axis_shear_mpa`, `von_mises_bound_mpa` | Predicted peak bending stress, neutral-axis shear, and combined upper bound in MPa |
| `elastic_plate_buckling_mpa` | Ideal elastic critical compressive stress of the widest clear wall in MPa |
| `aluminium_co2e_low_kg`, `aluminium_co2e_reference_kg`, `aluminium_co2e_high_kg` | Production proxies for the same design, in kg CO₂e |
| `baseline_6061_mass_kg` | Mass of the best feasible 6061-only solution, if one exists |

Missing outputs are Arrow nulls. Case and geometry identity both matter when preparing splits. For model evaluation, hold out groups by geometry and preferably entire span/load regions to prevent close design neighbors from leaking across training and test sets.

## Reproduce and verify

```bash
python -m pip install -r requirements.txt
python generate.py v0.1.0 --cases 65536 --seed 20261203
python verify.py v0.1.0 --sample-size 65536 --report v0.1.0/verification.json
```

Python 3.11 was used to generate this dataset. The release includes a manifest and the result of a separately implemented verifier that re-enumerated all 522 choices for every case. A rebuild uses the same seeded data and selection rules. The manifest generation timestamp changes.

Data and prose are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Python source is licensed under the [MIT license](LICENSE-CODE). Cite *PAVANA Aerospace. PAVANA Sustainable Aerospace Structures, v0.1.0 (2026).* Include the version, release URL, and dataset manifest hash when you use the data.
