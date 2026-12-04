"""Generate an open, reproducible civil-airframe beam sizing benchmark."""

import argparse
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


MODEL = "pavana-aluminium-box-beam-v1"
MATERIALS = ("6061-T6", "7075-T6")
DENSITY = np.array([2720.0, 2800.0])
ELASTIC_MODULUS = np.array([68.3e9, 71.0e9])
YIELD_STRESS = np.array([262e6, 475e6])
CARBON_INTENSITIES = (4.5, 15.1, 22.0)
CASES = {
    "span_mm": (550, 3000),
    "max_width_mm": (45, 180),
    "max_height_mm": (65, 250),
    "force_n": (120, 7500),
    "deflection_divisor": (100, 400),
}
SCHEMA = pa.schema([
    ("case_id", pa.int32()), ("support", pa.string()),
    *((name, pa.int32()) for name in CASES),
    ("status", pa.string()), ("material", pa.string()),
    ("width_mm", pa.int16()), ("height_mm", pa.int16()), ("wall_quarter_mm", pa.int16()),
    *((name, pa.float64()) for name in (
        "mass_kg", "deflection_mm", "bending_mpa", "neutral_axis_shear_mpa",
        "von_mises_bound_mpa", "elastic_plate_buckling_mpa",
        "aluminium_co2e_low_kg", "aluminium_co2e_reference_kg", "aluminium_co2e_high_kg",
        "baseline_6061_mass_kg",
    )),
], metadata={
    b"model": MODEL.encode(),
    b"evidence": b"analytical sizing under assumed loading, not measured",
    b"carbon_boundary": b"primary aluminium production proxy, no part manufacturing or use phase",
})


def cases(seed, count):
    rng = np.random.default_rng(seed)
    while True:
        supported = rng.integers(0, 2, count, dtype=np.int32)
        values = {key: rng.integers(low, high + 1, count, dtype=np.int32)
                  for key, (low, high) in CASES.items()}
        if np.unique(np.column_stack([supported, *values.values()]), axis=0).shape[0] == count:
            return supported.astype(bool), values


def array(values, column, missing=None):
    return pa.array(values, type=SCHEMA.field(column).type, mask=missing)


def evaluate(case_id, simple, samples):
    material, width_share, height_share, wall = np.array(
        list(product((0, 1), (65, 80, 100), (65, 80, 100), range(4, 33))),
        dtype=np.int32,
    ).T
    length = samples["span_mm"][:, None] / 1000
    force = samples["force_n"][:, None]
    width_mm = samples["max_width_mm"][:, None] * width_share // 100
    height_mm = samples["max_height_mm"][:, None] * height_share // 100
    b, h, t = width_mm / 1000, height_mm / 1000, wall / 4000
    inner_b, inner_h = b - 2 * t, h - 2 * t
    area = b * h - inner_b * inner_h
    inertia = (b * h ** 3 - inner_b * inner_h ** 3) / 12
    moment = force * length * np.where(simple[:, None], .25, 1.)
    shear = force * np.where(simple[:, None], .5, 1.)
    modulus = ELASTIC_MODULUS[material]
    bending = moment * h / (2 * inertia)
    first_moment = (b * h ** 2 - inner_b * inner_h ** 2) / 8
    tau = shear * first_moment / (inertia * 2 * t)
    stress = np.sqrt(bending ** 2 + 3 * tau ** 2)
    elastic_buckling = 4 * np.pi ** 2 * modulus / (12 * (1 - .33 ** 2)) * (
        t / np.maximum(inner_b, inner_h)
    ) ** 2
    deflection = force * length ** 3 / (
        np.where(simple[:, None], 48., 3.) * modulus * inertia
    )
    mass = length * area * DENSITY[material]
    eligible = (
        (inner_b > 0) & (inner_h > 0) & (length >= 8 * np.maximum(b, h))
        & (1.5 * stress <= YIELD_STRESS[material])
        & (1.5 * bending <= elastic_buckling)
        & (deflection <= length / samples["deflection_divisor"][:, None])
    )
    score = np.where(eligible, mass, np.inf)
    rows = np.arange(len(case_id))
    best = score.argmin(axis=1)
    absent = ~np.isfinite(score[rows, best])
    baseline = score[:, material == 0].min(axis=1)
    mass_selected = mass[rows, best]
    split = {
        "case_id": array(case_id, "case_id"),
        "support": array(np.where(simple, "simple_center", "cantilever"), "support"),
        **{key: array(values, key) for key, values in samples.items()},
        "status": array(np.where(absent, "no_feasible_grid_choice", "feasible"), "status"),
        "material": array(np.array(MATERIALS)[material[best]], "material", absent),
        "width_mm": array(width_mm[rows, best], "width_mm", absent),
        "height_mm": array(height_mm[rows, best], "height_mm", absent),
        "wall_quarter_mm": array(wall[best], "wall_quarter_mm", absent),
        "mass_kg": array(mass_selected, "mass_kg", absent),
        "deflection_mm": array(deflection[rows, best] * 1000, "deflection_mm", absent),
        "bending_mpa": array(bending[rows, best] / 1e6, "bending_mpa", absent),
        "neutral_axis_shear_mpa": array(tau[rows, best] / 1e6, "neutral_axis_shear_mpa", absent),
        "von_mises_bound_mpa": array(stress[rows, best] / 1e6, "von_mises_bound_mpa", absent),
        "elastic_plate_buckling_mpa": array(
            elastic_buckling[rows, best] / 1e6, "elastic_plate_buckling_mpa", absent,
        ),
        "baseline_6061_mass_kg": array(baseline, "baseline_6061_mass_kg", ~np.isfinite(baseline)),
    }
    for label, intensity in zip(("low", "reference", "high"), CARBON_INTENSITIES, strict=True):
        key = f"aluminium_co2e_{label}_kg"
        split[key] = array(mass_selected * intensity, key, absent)
    identity = np.column_stack([
        samples["span_mm"], width_mm[rows, best], height_mm[rows, best], wall[best], material[best],
    ])[~absent]
    return pa.table(split, schema=SCHEMA), identity, baseline[~absent] - mass_selected[~absent]


def generate(destination, count, seed):
    if not 1 <= count <= 2_000_000:
        raise ValueError("Choose a case count from 1 through 2,000,000")
    destination.mkdir(parents=True, exist_ok=True)
    final_path = destination / "structures.parquet"
    partial = destination / "structures.pending.parquet"
    receipt = destination / "manifest.json"
    if final_path.exists() or partial.exists() or receipt.exists():
        raise FileExistsError("Use a fresh output directory")
    simple, values = cases(seed, count)
    geometries, material_designs = set(), set()
    feasible = lighter_than_6061 = paired_baseline = 0
    with pq.ParquetWriter(partial, schema=SCHEMA, compression="zstd", compression_level=5) as writer:
        for start in range(0, count, 512):
            section = slice(start, min(start + 512, count))
            chunk, identity, deltas = evaluate(
                np.arange(section.start, section.stop), simple[section],
                {key: column[section] for key, column in values.items()},
            )
            writer.write_table(chunk)
            feasible += len(identity)
            paired_baseline += int(np.isfinite(deltas).sum())
            lighter_than_6061 += int((np.isfinite(deltas) & (deltas > 1e-12)).sum())
            for span, width, height, wall, alloy in identity.tolist():
                geometry = (span, min(width, height), max(width, height), wall)
                geometries.add(geometry)
                material_designs.add((*geometry, alloy))
    with partial.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    result = {
        "model": MODEL,
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "unique_cases": count,
        "feasible_optimized_cases": feasible,
        "no_feasible_grid_choice": count - feasible,
        "unique_feasible_geometries": len(geometries),
        "unique_feasible_geometry_material_pairs": len(material_designs),
        "case_count_with_feasible_6061_baseline": paired_baseline,
        "case_count_lighter_than_6061_baseline": lighter_than_6061,
        "candidate_configurations_per_case": 2 * 3 * 3 * 29,
        "material_lifecycle": "illustrative primary aluminium production, three scenarios per same result",
        "data_license": "CC-BY-4.0",
        "file": final_path.name,
        "bytes": partial.stat().st_size,
        "sha256": digest,
    }
    partial.replace(final_path)
    receipt.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cases", type=int, default=65_536)
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()
    print(json.dumps(generate(args.output, args.cases, args.seed), indent=2))
