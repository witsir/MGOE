"""Aggregate foreground-direction scores and paired seed-cluster comparisons.

Reads the additive ``scores_<arm>.json`` files from one or both protocol
directories.  Writes ``report.json``, ``paired.json`` and ``report.md`` in each
protocol directory; the source-clean directory additionally gets
``paired_cross_protocol.json`` and cross-protocol consistency checks.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
from pathlib import Path

CONDITIONS = ("clean", "supported", "unsupported", "sham")
ARMS = ("stock", "A0ft", "A1", "A2", "A5ab", "A3nb", "A3nbl05", "A2geo", "A5abgeo")
METRICS = ("foreground_direction_error_rate", "background_direction_error_rate",
           "within_tolerance_rate", "absrel", "valid_prediction_rate")
N_BOOT = 2000
RNG_SEED = 20261113


def _seed(case):
    return case.split("/")[0].split("_")[0]


def _mean(xs):
    return float(sum(xs) / len(xs)) if xs else None


def _pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    pos = q / 100.0 * (len(xs) - 1)
    lo, hi = int(pos), min(int(pos) + 1, len(xs) - 1)
    return float(xs[lo] + (xs[hi] - xs[lo]) * (pos - lo))


def _boot(values_by_seed, rng):
    seeds = list(values_by_seed)
    if not seeds:
        return None
    means = []
    for _ in range(N_BOOT):
        pool = [v for s in (rng.choice(seeds) for _ in seeds)
                for v in values_by_seed[s]]
        means.append(sum(pool) / len(pool))
    return [_pct(means, 2.5), _pct(means, 97.5)]


def _load_scores(directory):
    out = {}
    for path in sorted(glob.glob(os.path.join(directory, "scores_*.json"))):
        arm = os.path.basename(path)[len("scores_"):-len(".json")]
        out[arm] = json.load(open(path))["rows"]
    return out


def _rows_for(rows, region, condition, arm=None, metric_key="main"):
    selected = []
    for row in rows:
        if row["region"] != region or row["condition"] != condition:
            continue
        if arm is not None and row.get("arm") != arm:
            continue
        selected.append(row)
    return selected


def _metric_value(row, key, metric_key):
    if metric_key == "main":
        return row.get(key)
    fixed = row.get("fixed_supported_scale") or {}
    if fixed.get("status") != "ok":
        return None
    return fixed.get(key)


def validate_scores(scores, expected_cases=None):
    """Check duplicate rows, stable region digests and per-arm case coverage.

    ``expected_cases`` maps region -> case set.  Without it, the union of cases
    observed across arms is used as the expectation.
    """
    seen = set()
    duplicates = []
    digest_by_case_region = {}
    digest_mismatches = []
    cases_by_region_condition = {}
    n_rows = 0
    for arm in sorted(scores):
        for row in scores[arm]:
            n_rows += 1
            key = (arm, row["case"], row["condition"], row["region"])
            if key in seen:
                duplicates.append(list(key))
            else:
                seen.add(key)
            dkey = (row["case"], row["region"])
            digest = row.get("region_digest")
            if dkey in digest_by_case_region:
                if digest_by_case_region[dkey] != digest:
                    digest_mismatches.append(dict(
                        case=row["case"], region=row["region"],
                        expected=digest_by_case_region[dkey], observed=digest))
            else:
                digest_by_case_region[dkey] = digest
            cases_by_region_condition.setdefault(
                (row["region"], row["condition"]), {}).setdefault(
                    arm, set()).add(row["case"])
    missing = {}
    extra = {}
    expected_cases_by_region = {}
    expected_cases = expected_cases or {}
    for (region, condition), per_arm in cases_by_region_condition.items():
        if region in expected_cases:
            expected = set(expected_cases[region])
        else:
            expected = set().union(*per_arm.values())
        expected_cases_by_region.setdefault(region, set()).update(expected)
        for arm in sorted(scores):
            cases = per_arm.get(arm, set())
            miss = expected - cases
            surplus = cases - expected
            label = f"{arm}|{region}|{condition}"
            if miss:
                missing[label] = dict(count=len(miss), examples=sorted(miss)[:5])
            if surplus:
                extra[label] = dict(count=len(surplus),
                                    examples=sorted(surplus)[:5])
    return dict(
        n_rows=n_rows,
        n_arms=len(scores),
        duplicate_count=len(duplicates),
        duplicates=duplicates[:10],
        digest_mismatch_count=len(digest_mismatches),
        digest_mismatches=digest_mismatches[:10],
        missing_count=sum(v["count"] for v in missing.values()),
        missing=missing,
        extra_count=sum(v["count"] for v in extra.values()),
        extra=extra,
        expected_cases_by_region={
            k: len(v) for k, v in expected_cases_by_region.items()},
        complete=not (duplicates or digest_mismatches or missing or extra),
    )


def summarize_metrics(scores, region, metric_key):
    rng = random.Random(RNG_SEED)
    result = {}
    for arm in sorted(scores):
        rows = scores[arm]
        per_cond = {}
        for cond in CONDITIONS:
            sel = _rows_for(rows, region, cond)
            ok = [r for r in sel if r.get("status") == "ok"]
            block = {m: {} for m in METRICS}
            for m in METRICS:
                vals = [_metric_value(r, m, metric_key) for r in ok]
                vals = [v for v in vals if v is not None]
                by_seed = {}
                for r in ok:
                    value = _metric_value(r, m, metric_key)
                    if value is not None:
                        by_seed.setdefault(_seed(r["case"]), []).append(value)
                block[m] = dict(mean=_mean(vals), seed_boot_ci=_boot(by_seed, rng),
                                n_cases=len(sel), n_cases_ok=len(ok),
                                n_cases_failed=len(sel) - len(ok),
                                n_seeds=len(by_seed),
                                n_pixels=sum(int(r["n_pixels"]) for r in ok))
            per_cond[cond] = block
        result[arm] = per_cond
    return result


def _paired_values(a_rows, b_rows, region, cond_a, cond_b, metric, metric_key):
    all_a = {(r["case"], r["region"]) for r in a_rows
             if r["region"] == region and r["condition"] == cond_a}
    all_b = {(r["case"], r["region"]) for r in b_rows
             if r["region"] == region and r["condition"] == cond_b}
    a = {(r["case"], r["region"]): r for r in a_rows
         if r["region"] == region and r["condition"] == cond_a
         and r.get("status") == "ok"
         and _metric_value(r, metric, metric_key) is not None}
    b = {(r["case"], r["region"]): r for r in b_rows
         if r["region"] == region and r["condition"] == cond_b
         and r.get("status") == "ok"
         and _metric_value(r, metric, metric_key) is not None}
    keys = sorted(set(a) & set(b))
    expected = all_a | all_b
    missing = sorted(expected - set(keys))
    by_seed = {}
    diffs = []
    pixels = 0
    for key in keys:
        va = _metric_value(a[key], metric, metric_key)
        vb = _metric_value(b[key], metric, metric_key)
        diff = va - vb
        diffs.append(diff)
        by_seed.setdefault(_seed(key[0]), []).append(diff)
        pixels += int(a[key]["n_pixels"])
    return dict(delta_mean=_mean(diffs), delta_seed_boot_ci=_boot(by_seed,
            random.Random(RNG_SEED)), n_cases=len(keys), n_seeds=len(by_seed),
            n_pixels=pixels, n_expected_cases=len(expected),
            n_missing_cases=len(missing),
            missing_cases=[list(k) for k in missing[:10]],
            complete=not missing)


def paired_within(scores, region, metric_key="main"):
    out = {}
    for name, arm_a, arm_b in (("A2_vs_A1", "A2", "A1"),
                               ("A5ab_vs_A1", "A5ab", "A1")):
        if arm_a not in scores or arm_b not in scores:
            continue
        out[name] = {m: _paired_values(scores[arm_a], scores[arm_b], region,
                                       "supported", "supported", m, metric_key)
                     for m in METRICS}
    for arm in sorted(scores):
        out.setdefault(arm, {})
        for name, ca, cb in (("supported_vs_clean", "supported", "clean"),
                             ("supported_vs_unsupported", "supported", "unsupported"),
                             ("sham_vs_unsupported", "sham", "unsupported")):
            out[arm][name] = {m: _paired_values(scores[arm], scores[arm], region,
                                                ca, cb, m, metric_key)
                              for m in METRICS}
    return out


def cross_protocol(v2_scores, sc_scores, region):
    rng = random.Random(RNG_SEED)
    out = {}
    for arm in sorted(set(v2_scores) & set(sc_scores)):
        out[arm] = {}
        for m in METRICS:
            out[arm][m] = _paired_values(sc_scores[arm], v2_scores[arm], region,
                                         "supported", "supported", m, "main")
    return out


def cross_checks(v2_scores, sc_scores):
    checks = dict(cases=0, regions=0, digest_mismatches=[], scale_mismatches=[],
                  metric_mismatches=[])
    v2_index = {(arm, r["case"], r["condition"], r["region"]): r
                for arm, rows in v2_scores.items() for r in rows}
    sc_index = {(arm, r["case"], r["condition"], r["region"]): r
                for arm, rows in sc_scores.items() for r in rows}
    common = sorted(set(v2_index) & set(sc_index))
    checks["cases"] = len({k[1] for k in common})
    checks["regions"] = len({k[3] for k in common})
    for key in common:
        a, b = v2_index[key], sc_index[key]
        if a.get("region_digest") != b.get("region_digest"):
            checks["digest_mismatches"].append(key)
        if key[2] in ("clean", "unsupported", "sham"):
            if a.get("scale") != b.get("scale"):
                checks["scale_mismatches"].append(key)
            for m in METRICS:
                va, vb = a.get(m), b.get(m)
                if (va is None) != (vb is None) or (
                        va is not None and abs(va - vb) > 1e-12):
                    checks["metric_mismatches"].append((key, m, va, vb))
    checks["digest_mismatch_count"] = len(checks["digest_mismatches"])
    checks["scale_mismatch_count"] = len(checks["scale_mismatches"])
    checks["metric_mismatch_count"] = len(checks["metric_mismatches"])
    checks["unchanged_conditions_exact"] = (
        not checks["digest_mismatches"] and not checks["scale_mismatches"] and
        not checks["metric_mismatches"])
    checks["digest_mismatches"] = checks["digest_mismatches"][:5]
    checks["scale_mismatches"] = checks["scale_mismatches"][:5]
    checks["metric_mismatches"] = checks["metric_mismatches"][:5]
    return checks


def fmt(x):
    return "—" if x is None else f"{x:.4f}"


def ci(x):
    return "—" if x is None else f"[{x[0]:.4f}, {x[1]:.4f}]"


def markdown(protocol, report, paired, region):
    lines = [f"## {protocol} / {region}", ""]
    main = report["regions"][region]["main"]
    fg = {arm: main[arm]["supported"]["foreground_direction_error_rate"]["mean"]
          for arm in ARMS if arm in main}
    best = min((v for v in fg.values() if v is not None), default=None)
    lines += ["### supported 指标（case 等权；区间为 8-seed cluster bootstrap）", "",
              "| arm | fg error | bg error | within | AbsRel | valid | n_px |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        if arm not in main:
            continue
        d = main[arm]["supported"]
        f = fmt(d["foreground_direction_error_rate"]["mean"])
        if best is not None and fg.get(arm) == best:
            f = f"**{f}**"
        lines.append("| %s | %s | %s | %s | %s | %s | %d |" % (
            arm, f, fmt(d["background_direction_error_rate"]["mean"]),
            fmt(d["within_tolerance_rate"]["mean"]), fmt(d["absrel"]["mean"]),
            fmt(d["valid_prediction_rate"]["mean"]),
            d["foreground_direction_error_rate"]["n_pixels"]))
    lines += ["", "粗体仅表示同表 foreground rate 最小值，不代表显著性。", ""]
    lines += ["### 各条件 foreground rate（各条件独立 control 尺度）", "",
              "| arm | clean | supported | unsupported | sham |",
              "|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        if arm not in main:
            continue
        vals = []
        for c in ("clean", "supported", "unsupported", "sham"):
            v = main[arm][c]["foreground_direction_error_rate"]["mean"]
            vals.append(fmt(v))
        lines.append("| %s | %s | %s | %s | %s |" % (arm, *vals))
    lines += ["", "### fixed-supported-scale foreground rate（敏感性）", "",
              "| arm | clean | supported | unsupported | sham |",
              "|---|---:|---:|---:|---:|"]
    fixed = report["regions"][region]["fixed_supported_scale"]
    for arm in ARMS:
        if arm not in fixed:
            continue
        vals = [fixed[arm][c]["foreground_direction_error_rate"]["mean"]
                for c in ("clean", "supported", "unsupported", "sham")]
        lines.append("| %s | %s | %s | %s | %s |" % (arm, *map(fmt, vals)))
    lines.append("")
    lines += ["", "### 主配对差（foreground rate；负值表示前者更低）", "",
              "| contrast | delta | 95% CI | n_cases | n_seeds |",
              "|---|---:|---|---:|---:|"]
    for name in ("A2_vs_A1", "A5ab_vs_A1"):
        q = paired.get(name, {}).get("foreground_direction_error_rate")
        if q:
            lines.append("| %s | %+.4f | %s | %d | %d |" % (
                name, q["delta_mean"], ci(q["delta_seed_boot_ci"]),
                q["n_cases"], q["n_seeds"]))
    lines += ["", "### 其他对比（foreground rate）", "",
              "| arm | contrast | delta | 95% CI |", "|---|---|---:|---|"]
    for arm in ARMS:
        if arm not in paired:
            continue
        for name in ("supported_vs_clean", "supported_vs_unsupported",
                     "sham_vs_unsupported"):
            q = paired[arm].get(name, {}).get("foreground_direction_error_rate")
            if q:
                lines.append("| %s | %s | %+.4f | %s |" % (
                    arm, name, q["delta_mean"], ci(q["delta_seed_boot_ci"])))
    lines.append("")
    return "\n".join(lines)


def summarize_one(name, out, scores):
    val = json.loads((out / "validation.json").read_text())
    val_cases = val.get("cases", {})
    expected = None
    if val_cases:
        expected = {
            "common": set(val_cases),
            "object": {case for case, rec in val_cases.items()
                       if int(rec.get("n_object") or 0) > 0},
        }
    population = validate_scores(scores, expected)
    expected_arms = set(val.get("arms", {}))
    missing_arms = sorted(expected_arms - set(scores))
    population["n_expected_arms"] = len(expected_arms)
    population["missing_arms"] = missing_arms
    population["complete"] = population["complete"] and not missing_arms
    if population["duplicate_count"] or population["digest_mismatch_count"]:
        raise ValueError(
            f"{name}: duplicate rows={population['duplicate_count']}, "
            f"region digest mismatches={population['digest_mismatch_count']}")
    report = dict(protocol=name, metric_version="foreground_direction_v1",
                  aggregation="case-equal mean; 8-seed cluster bootstrap",
                  completeness=population, regions={})
    paired = {}
    for region in ("common", "object"):
        report["regions"][region] = dict(
            main=summarize_metrics(scores, region, "main"),
            fixed_supported_scale=summarize_metrics(scores, region, "fixed"),
        )
        paired[region] = paired_within(scores, region)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    (out / "paired.json").write_text(json.dumps(paired, indent=2))
    checks = val.get("checks", {})
    n_cases = val.get("n_cases", 0)
    family = checks.get("protocol_family", "v2")
    val["foreground_completeness"] = population
    (out / "validation.json").write_text(json.dumps(val, indent=2))
    md = "# Foreground-direction error\n\n"
    md += ("Metric: `D_hat < D - tau`; `tau=max(0.10 m, 0.05 D)`. "
           "E_common is fixed from GT and the target occluder mask; "
           "E_object = E_common & object_region (empty geometry excluded).\n\n")
    md += (f"E_common equals T in {checks.get('common_equals_target_cases')}/"
           f"{n_cases} cases; empty common cases: "
           f"{len(checks.get('empty_common_cases', []))}; empty object cases: "
           f"{len(checks.get('empty_object_cases', []))}.\n\n")
    md += (f"Population check: {population['n_rows']} rows, "
           f"{population['n_arms']} arms, duplicates="
           f"{population['duplicate_count']}, digest mismatches="
           f"{population['digest_mismatch_count']}, missing cases="
           f"{population['missing_count']}, extra cases="
           f"{population['extra_count']}, missing arms="
           f"{len(population['missing_arms'])}; paired comparisons report their "
           "own n_expected_cases/n_missing_cases.\n\n")
    if not population["complete"]:
        md += ("**Incomplete population: the tables below use only available "
               "rows; see validation.json and paired.json before comparing "
               "arms.**\n\n")
    if family == "v1":
        md += ("v1 has no physical balloon/occluded-depth arrays; the foreground "
               "is the shared target-frame person+box mask.\n\n")
    for region in ("common", "object"):
        md += markdown(name, report, paired[region], region) + "\n"
    (out / "report.md").write_text(md)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v1", type=Path, default=None)
    ap.add_argument("--v2", type=Path, default=None)
    ap.add_argument("--source-clean", type=Path, default=None)
    a = ap.parse_args()
    jobs = [(name, out) for name, out in (("v1", a.v1), ("v2", a.v2),
                                          ("source-clean", a.source_clean))
            if out is not None]
    if not jobs:
        raise SystemExit("provide at least one of --v1/--v2/--source-clean")
    scores_map = {}
    for name, out in jobs:
        scores = _load_scores(out)
        scores_map[name] = scores
        summarize_one(name, out, scores)
    if "v2" in scores_map and "source-clean" in scores_map:
        cross = {}
        for region in ("common", "object"):
            cross[region] = cross_protocol(scores_map["v2"],
                                           scores_map["source-clean"], region)
        (a.source_clean / "paired_cross_protocol.json").write_text(
            json.dumps(cross, indent=2))
        md_path = a.source_clean / "report.md"
        md = md_path.read_text()
        md += "\n## cross-protocol: new supported − old supported（foreground rate）\n\n"
        md += "| arm | delta | 95% CI | n_cases | n_seeds |\n|---|---:|---|---:|---:|\n"
        for arm in ARMS:
            q = cross.get("common", {}).get(arm, {}).get(
                "foreground_direction_error_rate")
            if q:
                md += "| %s | %+.4f | %s | %d | %d |\n" % (
                    arm, q["delta_mean"], ci(q["delta_seed_boot_ci"]),
                    q["n_cases"], q["n_seeds"])
        md += ("\n负值表示 source-clean supported 的前景方向错误率更低；"
               "区间跨零不表示稳定改善。\n")
        md_path.write_text(md)
        checks = cross_checks(scores_map["v2"], scores_map["source-clean"])
        val_path = a.source_clean / "validation.json"
        validation = json.loads(val_path.read_text())
        validation["cross_protocol"] = checks
        val_path.write_text(json.dumps(validation, indent=2))
        print(json.dumps(dict(arms=len(scores_map["source-clean"]),
                              cross_checks=checks), indent=2))
    else:
        print(json.dumps(dict(protocols=list(scores_map),
                              arms=len(next(iter(scores_map.values())))),
                         indent=2))


if __name__ == "__main__":
    main()
