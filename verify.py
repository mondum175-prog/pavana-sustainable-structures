"""Independently audit the PAVANA analytical beam dataset release."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.parquet as parquet


CASE_FIELDS = (
    "case_id", "support", "span_mm", "max_width_mm", "max_height_mm",
    "force_n", "deflection_divisor",
)
GEOMETRY_FIELDS = ("material", "width_mm", "height_mm", "wall_quarter_mm")
RESULT_FIELDS = (
    "mass_kg", "deflection_mm", "bending_mpa", "neutral_axis_shear_mpa",
    "von_mises_bound_mpa", "elastic_plate_buckling_mpa", "aluminium_co2e_low_kg",
    "aluminium_co2e_reference_kg", "aluminium_co2e_high_kg",
)
BASELINE = "baseline_6061_mass_kg"
REQUIRED_FIELDS = CASE_FIELDS + ("status",) + GEOMETRY_FIELDS + RESULT_FIELDS + (BASELINE,)
MATERIALS = {
    "6061-T6": (2720., 68.3e9, 262.),
    "7075-T6": (2800., 71.0e9, 475.),
}
SUPPORTS = ("cantilever", "simple_center")
SHAPE_FRACTIONS = (65, 80, 100)
CARBON_FACTORS = (4.5, 15.1, 22.0)
CASE_RANGES = {
    "span_mm": (550, 3000),
    "max_width_mm": (45, 180),
    "max_height_mm": (65, 250),
    "force_n": (120, 7500),
    "deflection_divisor": (100, 400),
}
RELEASE_METADATA = {
    b"model": b"pavana-aluminium-box-beam-v1",
    b"evidence": b"analytical sizing under assumed loading, not measured",
    b"carbon_boundary": b"primary aluminium production proxy, no part manufacturing or use phase",
}
RELATIVE_TOLERANCE = 2e-5
ABSOLUTE_TOLERANCE = 1e-8


def demand(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def key_count(columns):
    """Count sorted, exact multi-column keys without hash collisions."""
    if len(columns[0]) == 0:
        return 0
    order = np.lexsort(columns)
    changed = np.zeros(len(order) - 1, dtype=bool)
    for column in columns:
        ordered = column[order]
        changed |= ordered[1:] != ordered[:-1]
    return 1 + int(np.count_nonzero(changed))


def compare(actual, expected, name):
    demand(np.allclose(actual, expected, rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE),
           f"{name} disagrees with the independent calculation")


def at_most(actual, limit, name):
    tolerance = RELATIVE_TOLERANCE * np.abs(limit) + ABSOLUTE_TOLERANCE
    demand(np.all(actual <= limit + tolerance), f"{name} exceeds the release limit")


def exact_mass_score(span_mm, width_mm, height_mm, wall_quarter_mm, material):
    # The complete grid uses multiples of a quarter millimetre. Compare integer
    # mass numerators so analytically equivalent geometries really do tie.
    b = 4 * int(width_mm)
    h = 4 * int(height_mm)
    t = int(wall_quarter_mm)
    area_quarter_mm2 = b * h - (b - 2 * t) * (h - 2 * t)
    return int(span_mm) * area_quarter_mm2 * int(MATERIALS[material][0])


def section_outcomes(material, span_m, width_m, height_m, wall_m, force_n, is_cantilever):
    """Reconstruct raw SI properties with scalar inputs or independent arrays."""
    density, modulus, _yield_mpa = material
    bore_width = width_m - 2 * wall_m
    bore_height = height_m - 2 * wall_m
    outside_area = width_m * height_m
    bore_area = bore_width * bore_height
    second_moment = (outside_area * height_m**2 - bore_area * bore_height**2) / 12
    first_moment = (outside_area * height_m - bore_area * bore_height) / 8
    load_arm = np.where(is_cantilever, span_m, span_m / 4)
    reaction = np.where(is_cantilever, force_n, force_n / 2)
    flexural_stress = force_n * load_arm * height_m / (2e6 * second_moment)
    shear_stress = reaction * first_moment / (2e6 * second_moment * wall_m)
    bending_multiplier = np.where(is_cantilever, 3, 48)
    deflection_mm = 1000 * force_n * span_m**3 / (bending_multiplier * modulus * second_moment)
    plate_width = np.maximum(bore_width, bore_height)
    plate_stress = math.pi**2 * modulus * (wall_m / plate_width)**2 / (3e6 * (1 - .33**2))
    mass = (outside_area - bore_area) * span_m * density
    return (
        mass, deflection_mm, flexural_stress, shear_stress,
        np.sqrt(flexural_stress**2 + 3 * shear_stress**2), plate_stress,
        *(mass * coefficient for coefficient in CARBON_FACTORS),
    )


def numerical_audit(columns):
    rows = len(columns["case_id"])
    demand(rows > 0, "Dataset is empty")
    demand(np.array_equal(columns["case_id"], np.arange(rows)), "Case IDs must be consecutive from zero")
    support = columns["support"]
    demand(np.isin(support, SUPPORTS).all(), "Unrecognized support class")
    positive = CASE_FIELDS[2:]
    for field, (lower, upper) in CASE_RANGES.items():
        values = columns[field]
        demand(((values >= lower) & (values <= upper)).all(), f"{field} is outside the case range")
    cantilever = support == "cantilever"
    case_keys = [cantilever, *(columns[field] for field in positive)]
    demand(key_count(case_keys) == rows, "Duplicate physical load/envelope/deflection cases")

    status = columns["status"]
    demand(np.isin(status, ["feasible", "no_feasible_grid_choice"]).all(), "Unrecognized result status")
    feasible = status == "feasible"
    chosen = columns["material"][feasible]
    demand(np.isin(chosen, list(MATERIALS)).all(), "Unexpected material label")
    demand(all(value is None for value in columns["material"][~feasible]),
           "Infeasible case contains a material")
    for field in GEOMETRY_FIELDS[1:] + RESULT_FIELDS:
        values = columns[field]
        demand(np.isfinite(values[feasible]).all() and (values[feasible] > 0).all(),
               f"Missing, nonpositive or nonfinite {field} for a feasible case")
        demand(np.isnan(values[~feasible]).all(), f"Infeasible case contains {field}")
    first_alloy = chosen == "6061-T6"
    span_mm, width_mm, height_mm, wall_quarter_mm = (
        columns[field][feasible] for field in ("span_mm", "width_mm", "height_mm", "wall_quarter_mm")
    )
    demand((span_mm >= 8 * np.maximum(width_mm, height_mm)).all(), "Slenderness < 8")
    demand((np.minimum(width_mm, height_mm) > wall_quarter_mm / 2).all(), "Nonpositive bore")
    demand(((wall_quarter_mm >= 4) & (wall_quarter_mm <= 32) &
            (wall_quarter_mm == np.floor(wall_quarter_mm))).all(), "Wall is outside the integer quarter-mm grid")
    for name, chosen_dim in (("width", width_mm), ("height", height_mm)):
        envelope = columns[f"max_{name}_mm"][feasible]
        allowed = np.logical_or.reduce([chosen_dim == np.floor(envelope * fraction / 100)
                                        for fraction in SHAPE_FRACTIONS])
        demand(allowed.all(), f"Selected {name} is outside the declared shape grid")

    density, modulus, allowable = (
        np.where(first_alloy, first, second)
        for first, second in zip(*MATERIALS.values(), strict=True)
    )
    reconstructed = section_outcomes(
        (density, modulus, allowable), span_mm / 1000, width_mm / 1000, height_mm / 1000,
        wall_quarter_mm / 4000, columns["force_n"][feasible], cantilever[feasible],
    )
    for field, expected in zip(RESULT_FIELDS, reconstructed, strict=True):
        compare(columns[field][feasible], expected, field)
    mass, deflection, bending, _shear, von_mises, buckling, *_carbon = reconstructed
    at_most(1.5 * von_mises, allowable, "Factored von Mises bounding stress")
    at_most(1.5 * bending, buckling, "Factored plate-buckling demand")
    at_most(deflection, span_mm / columns["deflection_divisor"][feasible], "Deflection")

    baseline = columns[BASELINE]
    demand(np.isnan(baseline[~feasible]).all(), "Infeasible case contains an alloy baseline")
    demand((np.isnan(baseline) | (np.isfinite(baseline) & (baseline > 0))).all(), "Invalid alloy baseline")
    compare(baseline[feasible][first_alloy], mass[first_alloy], BASELINE)
    has_baseline = np.isfinite(baseline[feasible])
    at_most(mass[has_baseline], baseline[feasible][has_baseline], "Winner mass relative to baseline")

    cross_section_keys = [first_alloy, width_mm, height_mm, wall_quarter_mm]
    side_a = np.minimum(width_mm, height_mm)
    side_b = np.maximum(width_mm, height_mm)
    rotation_invariant = [side_a, side_b, wall_quarter_mm]
    return {
        "cases": rows,
        "unique_case_keys": rows,
        "feasible_cases": int(np.count_nonzero(feasible)),
        "infeasible_cases": int(np.count_nonzero(~feasible)),
        "unique_feasible_cross_sections_with_material": key_count(cross_section_keys),
        "unique_feasible_cross_sections_with_material_ignoring_rotation": key_count(
            [first_alloy, *rotation_invariant]
        ),
        "unique_feasible_geometries_without_material": key_count(
            [span_mm, *rotation_invariant]
        ),
        "unique_feasible_span_section_material_configurations": key_count(
            [span_mm, first_alloy, *rotation_invariant]
        ),
        "case_count_with_feasible_6061_baseline": int(np.count_nonzero(has_baseline)),
        "case_count_lighter_than_6061_baseline": int(np.count_nonzero(
            baseline[feasible] - columns["mass_kg"][feasible] > 1e-12
        )),
        "unique_case_inputs": {field: int(np.unique(columns[field]).size) for field in CASE_FIELDS[1:]},
        "winner_material_counts": {material: int(np.count_nonzero(chosen == material)) for material in MATERIALS},
    }


def scalar_winners(case):
    """Exhaust the full discrete grid with scalar Python, independent of the generator."""
    span = case["span_mm"] * .001
    force = case["force_n"]
    shear_reaction, bending_moment, deflection_scale = (
        (force, force * span, force * span**3 / 3) if case["support"] == "cantilever"
        else (.5 * force, .25 * force * span, force * span**3 / 48)
    )
    widths = sorted({int(case["max_width_mm"]) * fraction // 100 for fraction in SHAPE_FRACTIONS})
    heights = sorted({int(case["max_height_mm"]) * fraction // 100 for fraction in SHAPE_FRACTIONS})
    best = None
    baseline = None
    for name, material in MATERIALS.items():
        _density, modulus, tensile_yield = material
        for width_mm, height_mm, wall_quarter_mm in itertools.product(widths, heights, range(4, 33)):
            if case["span_mm"] < 8 * max(width_mm, height_mm):
                continue
            b, h, t = width_mm * .001, height_mm * .001, wall_quarter_mm * .00025
            if min(b, h) <= 2 * t:
                continue
            inertia = (b * h**3 - (b - 2 * t) * (h - 2 * t)**3) / 12
            if deflection_scale / (inertia * modulus) > span / case["deflection_divisor"]:
                continue
            normal = bending_moment * h / (2 * inertia)
            q = (b * h**2 - (b - 2 * t) * (h - 2 * t)**2) / 8
            shear = shear_reaction * q / (2 * inertia * t)
            if 1.5 * math.hypot(normal, math.sqrt(3) * shear) > tensile_yield * 1e6:
                continue
            buckling = 4 * math.pi**2 * modulus / (12 * (1 - .33**2)) * (t / (max(b, h) - 2 * t))**2
            if 1.5 * normal > buckling:
                continue
            numerator = exact_mass_score(case["span_mm"], width_mm, height_mm, wall_quarter_mm, name)
            if best is None or numerator < best[0]:
                best = (numerator, name, width_mm, height_mm, wall_quarter_mm)
            if name == "6061-T6" and (baseline is None or numerator < baseline):
                baseline = numerator
    return best, baseline


def scalar_audit(columns, sample_size):
    """Check random IDs and cover all observed support, status and material strata."""
    count = len(columns["case_id"])
    rng = np.random.default_rng(123978)
    selected = {0, count - 1}
    for field in ("force_n", "span_mm", "max_width_mm", "max_height_mm", "deflection_divisor"):
        selected.update(int(index) for index in (columns[field].argmin(), columns[field].argmax()))
    for support, material in itertools.product(SUPPORTS, [None, *MATERIALS]):
        stratum = np.flatnonzero((columns["support"] == support) & (columns["material"] == material))
        if stratum.size:
            selected.update(int(index) for index in rng.choice(stratum, min(4, len(stratum)), replace=False))
    selected.update(int(index) for index in rng.choice(count, min(sample_size, count), replace=False))
    tied_alternatives = 0
    for index in sorted(selected):
        case = {name: columns[name][index] for name in REQUIRED_FIELDS}
        winner, baseline = scalar_winners(case)
        if winner is None:
            demand(case["status"] == "no_feasible_grid_choice", f"Case {index} has an infeasible optimum")
        else:
            demand(case["status"] == "feasible", f"Case {index} misses a feasible grid configuration")
            numerator, *configuration = winner
            compare(case["mass_kg"], numerator / 16e9, f"Case {index} minimum mass")
            observed = [case[field] for field in GEOMETRY_FIELDS]
            if configuration != observed:
                material, width, height, wall = observed
                actual = exact_mass_score(case["span_mm"], width, height, wall, material)
                demand(actual == numerator, f"Case {index} does not have the exact minimum grid mass")
                tied_alternatives += 1
        if baseline is None:
            demand(np.isnan(case[BASELINE]), f"Case {index} has an unsupported 6061 baseline")
        else:
            compare(case[BASELINE], baseline / 16e9, f"Case {index} minimum 6061 baseline")
    return sorted(selected), tied_alternatives


def verify(path, sample_size):
    strings = ("status", "support", "material")
    integers = ("case_id", *CASE_RANGES, *GEOMETRY_FIELDS[1:])
    is_parquet = path.suffix.lower() == ".parquet"
    if is_parquet:
        table = parquet.read_table(path)
        metadata = table.schema.metadata or {}
        demand(all(metadata.get(key) == value for key, value in RELEASE_METADATA.items()),
               "Source-method and carbon-boundary metadata do not match the release contract")
    else:
        types = {field: pa.string() for field in strings}
        types.update({field: pa.int32() for field in integers})
        types.update({field: pa.float64() for field in (*RESULT_FIELDS, BASELINE)})
        table = csv.read_csv(path, convert_options=csv.ConvertOptions(column_types=types, strings_can_be_null=True))
    demand(set(REQUIRED_FIELDS) <= set(table.column_names), "Dataset schema is missing required fields")
    for field in REQUIRED_FIELDS:
        arrow_col = table[field]
        if field in CASE_FIELDS + ("status",):
            demand(arrow_col.null_count == 0, f"Null identity/control field {field}")
        if field in integers:
            demand(pa.types.is_integer(arrow_col.type), f"{field} requires an integer Arrow column")
        if field in RESULT_FIELDS + (BASELINE,):
            demand(pa.types.is_floating(arrow_col.type), f"{field} requires a floating-point Arrow column")
        if field in GEOMETRY_FIELDS + RESULT_FIELDS:
            infeasible = np.count_nonzero(table["status"].to_numpy() == "no_feasible_grid_choice")
            demand(arrow_col.null_count == infeasible, f"{field} does not use nulls for all infeasible cases")
    columns = {field: table[field].to_numpy() for field in REQUIRED_FIELDS}
    report = numerical_audit(columns)
    checked_ids, tied_alternatives = scalar_audit(columns, sample_size)
    digest = sha256(path)
    manifest = path.with_name("manifest.json")
    manifest_checked = is_parquet and manifest.is_file()
    if manifest_checked:
        claims = json.loads(manifest.read_text(encoding="utf-8"))
        expected = {
            "file": path.name,
            "sha256": digest,
            "bytes": path.stat().st_size,
            "unique_cases": report["unique_case_keys"],
            "feasible_optimized_cases": report["feasible_cases"],
            "no_feasible_grid_choice": report["infeasible_cases"],
            "unique_feasible_geometries": report["unique_feasible_geometries_without_material"],
            "unique_feasible_geometry_material_pairs": report["unique_feasible_span_section_material_configurations"],
            "case_count_with_feasible_6061_baseline": report["case_count_with_feasible_6061_baseline"],
            "case_count_lighter_than_6061_baseline": report["case_count_lighter_than_6061_baseline"],
            "candidate_configurations_per_case": 2 * 3 * 3 * 29,
            "data_license": "CC-BY-4.0",
        }
        for field, value in expected.items():
            demand(claims.get(field) == value, f"Manifest field {field} disagrees with the validated table")
    return {
        "status": "pass",
        "dataset": path.name,
        "sha256": digest,
        "manifest_checked": manifest_checked,
        **report,
        "independently_enumerated_cases": len(checked_ids),
        "independently_enumerated_case_ids": "all" if len(checked_ids) == len(table) else checked_ids,
        "sampled_equal_mass_alternative_optima": tied_alternatives,
        "checks": [
            "Exact unique load/envelope/deflection-case keys",
            "All feasible rows reproduce analytical section, bending, shear, deflection and plate results",
            "All feasible rows meet the declared grid, yield, elastic buckling and deflection screens",
            "Modeled primary aluminium production carbon scenarios reproduce from mass",
            "Independent scalar enumeration reproduces checked minimum masses and 6061 baselines",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Release directory or beam table (.parquet or .csv)")
    parser.add_argument("--sample-size", type=int, default=64)
    parser.add_argument("--report", type=Path, help="Optional JSON verification report")
    args = parser.parse_args(argv)
    path = args.dataset / "structures.parquet" if args.dataset.is_dir() else args.dataset
    if args.sample_size < 1 or path.suffix.lower() not in (".csv", ".parquet"):
        parser.error("A positive sample size and an input table in Parquet or CSV format are required")
    try:
        report = verify(path, args.sample_size)
    except (ValueError, TypeError, OSError) as error:
        parser.exit(1, f"Verification failed: {error}\n")
    contents = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.report:
        args.report.write_text(contents, encoding="utf-8")
    print(contents, end="")


if __name__ == "__main__":
    main()
