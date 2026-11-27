"""Build the machine-readable external-baseline ledger and markdown result page."""
from __future__ import annotations

import argparse
import datetime as _dt
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import report  # noqa: E402
from common import (METHOD_LABELS, METHODS, OUTPUT_ROOT, PROTOCOL_VERSION, REPO,
                    SHARED_ROOT, read_json, sha256_file, write_json_atomic)

COMBOS = (("bonn", 10), ("bonn", 16), ("bonn", 24), ("tum", 24))
DEFAULT_MD = os.path.join(REPO, "docs", "evaluation", "external-raw-pose-results.md")


def _median(xs):
    xs = [float(x) for x in xs if x is not None and np.isfinite(x)]
    return float(np.median(xs)) if xs else None


def _fmt(x, nd=1):
    return "—" if x is None else f"{x:.{nd}f}"


def _resources(input_digest: str, run_id: str) -> dict:
    out = {}
    for method in METHODS:
        rows = {}
        for ds in ("bonn", "tum"):
            run_dir = os.path.join(OUTPUT_ROOT, PROTOCOL_VERSION, ds, input_digest,
                                   method, run_id)
            if not os.path.isdir(os.path.join(run_dir, "samples")):
                continue
            timings, failures, ok = [], [], 0
            for sid in sorted(os.listdir(os.path.join(run_dir, "samples"))):
                sdir = os.path.join(run_dir, "samples", sid)
                if not os.path.isdir(sdir):
                    continue
                st = os.path.join(sdir, "status.json")
                if os.path.exists(st):
                    s = read_json(st)
                    if s.get("status") == "success":
                        ok += 1
                    else:
                        failures.append(dict(sample_id=sid, error=s.get("error")))
                tp = os.path.join(sdir, "timing.json")
                if os.path.exists(tp):
                    timings.append(read_json(tp))
            rows[ds] = dict(
                n_ok=ok, n_timing=len(timings), n_fail=len(failures),
                median_total_s=_median([t.get("total_s") for t in timings]),
                median_go_s=_median([t.get("go_s") for t in timings]),
                peak_mem_mb=max([t.get("peak_mem_mb") or 0 for t in timings], default=None),
                gpu=sorted({t.get("gpu") for t in timings if t.get("gpu")}),
                gpu_hours=sum(float(t.get("total_s") or 0) for t in timings) / 3600.0,
                failures=failures[:20],
            )
        out[method] = rows
    return out


def _resource_md(resources: dict) -> str:
    lines = ["| 方法 | 数据集 | 成功/有计时 | 中位总耗时 (s) | 中位 GO (s) | 峰值显存 (MB) | GPU | 计时样本 GPU·h |",
             "|---|---|---:|---:|---:|---:|---|---:|"]
    for method, rows in resources.items():
        for ds, r in rows.items():
            if not r.get("n_timing"):
                continue
            lines.append(
                f"| {METHOD_LABELS[method]} | {ds} | {r['n_ok']}/{r['n_timing']} | "
                f"{_fmt(r['median_total_s'])} | {_fmt(r['median_go_s'])} | "
                f"{_fmt(r['peak_mem_mb'], 0)} | {','.join(r['gpu']) or '—'} | "
                f"{r['gpu_hours']:.2f} |")
    return "\n".join(lines)


def _coverage_md(ledger: dict) -> str:
    lines = ["| 方法 | Bonn n10 | Bonn n16 | Bonn n24 | TUM n24 |",
             "|---|---:|---:|---:|---:|"]
    for method in METHODS:
        vals = []
        for ds, tier in COMBOS:
            rec = ledger["results"].get(f"{ds}_n{tier}", {}).get("methods", {}).get(method, {})
            vals.append(f"{rec.get('n_ok', 0)}/{rec.get('n_expected', 0)}"
                        if rec else "missing")
        lines.append(f"| {METHOD_LABELS[method]} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def render_details(ledger):
    parts = ["# 外部 raw pose 比较明细", "本页由机读台账生成；实验解读见[主报告](external-raw-pose-results.md)。",
             f"协议：`{ledger['version']}`；运行：`{ledger['run_id']}`；输入：`{ledger['input_digest']}`。",
             "## 覆盖", _coverage_md(ledger), "## 运行资源", _resource_md(ledger["resources"]),
             "耗时含加载、前处理、前向、辅助 mask/flow 与内部 GO，不含评分。GPU 型号不同，不能直接归因为算法速度差。",
             "绝对误差表按未舍入值加粗列内最低值。TUM 先取各源序列内的中位数，再对源序列取中位数。"]
    parts.extend(report.render_markdown(r) for r in ledger["results"].values())
    return "\n\n".join(parts).rstrip() + "\n"


def render_primary(ledger):
    parts = []
    for r in ledger["results"].values():
        tum = r["dataset"] == "tum"
        group = "motion_main" if tum else "dynamic"
        parts.extend([f"### {r['dataset'].upper()} n{r['tier']}", report.absolute_table(r, group)])
        stock = r["occam"].get("stock", {}).get("per", {})
        table = ["| 对 Stock VGGT 的动态组 ATE 配对 | 视频/源序列数 | Δ 中位 (m) | 95% CI (m) |",
                 "|---|---:|---:|---|"]
        for method in METHODS:
            rec = r["methods"].get(method, {})
            ext, ref = {}, {}
            for sid, pred in rec.get("per", {}).items():
                unit = sid.removeprefix("tum/") if tum else pred["seq"]
                if unit not in stock or unit not in r["common_units"]:
                    continue
                if (pred["seq"] in report.tum_io.STATIC_REF if tum else pred["group"] != "dynamic"):
                    continue
                x, y = pred["pose"].get("ate_m"), stock[unit]["pose"].get("ate_m")
                if x is None or y is None or not np.isfinite([x, y]).all():
                    continue
                ext.setdefault(pred["seq"], []).append(x)
                ref.setdefault(pred["seq"], []).append(y)
            st = report.paired_stats({k: np.median(v) for k, v in ext.items()},
                                     {k: np.median(v) for k, v in ref.items()}, False, None)
            if st:
                lo, hi = st["ci95"]
                table.append(f"| {rec['label']} | {st['n']} | {st['median_delta']:+.4g} | [{lo:+.4g}, {hi:+.4g}] |")
        parts.append("\n".join(table))
    return "\n\n".join(parts)


def render_docs(ledger, main_path, details_path):
    main_path = Path(main_path)
    before, after = "<!-- external-pose:begin -->", "<!-- external-pose:end -->"
    original = main_path.read_text()
    if original.count(before) != 1 or original.count(after) != 1 or original.index(before) >= original.index(after):
        raise ValueError(f"Missing or invalid table markers in {main_path}")
    start, tail = original.split(before)
    _, end = tail.split(after)
    main_path.write_text(start + before + "\n\n" + render_primary(ledger) + "\n\n" + after + end)
    Path(details_path).write_text(render_details(ledger))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-digest")
    ap.add_argument("--render-only", action="store_true", help="render from --out-json without rebuilding scores")
    ap.add_argument("--details", default=os.path.join(os.path.dirname(DEFAULT_MD), "external-raw-pose-details.md"))
    ap.add_argument("--run-id", default="raw_v1")
    ap.add_argument("--out-json", default=os.path.join(REPO, "docs", "evaluation",
                                                        "pose-baselines-evidence.json"))
    ap.add_argument("--out-md", default=DEFAULT_MD)
    args = ap.parse_args()
    if args.render_only:
        render_docs(read_json(args.out_json), args.out_md, args.details)
        return 0
    if not args.input_digest:
        ap.error("--input-digest is required to build the ledger")
    man_path = os.path.join(SHARED_ROOT, args.input_digest, "input_manifest.json")
    man = read_json(man_path)
    ledger = dict(version=PROTOCOL_VERSION, input_digest=args.input_digest,
                  input_manifest_sha256=sha256_file(man_path),
                  generated_at=_dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                  run_id=args.run_id, results={}, runs={}, resources={})
    for method in METHODS:
        found = {}
        for ds in ("bonn", "tum"):
            p = os.path.join(OUTPUT_ROOT, PROTOCOL_VERSION, ds, args.input_digest,
                             method, args.run_id, "run.json")
            if os.path.exists(p):
                r = read_json(p)
                found[ds] = r.get("meta", {}).get("base", {})
        ledger["runs"][method] = found

    for ds, tier in COMBOS:
        res = report.build(ds, tier, args.input_digest, args.run_id)
        key = f"{ds}_n{tier}"
        ledger["results"][key] = res
        summary_path = os.path.join(OUTPUT_ROOT, PROTOCOL_VERSION, ds, args.input_digest,
                                    "summary", args.run_id, f"n{tier}.json")
        write_json_atomic(summary_path, res)
    ledger["resources"] = _resources(args.input_digest, args.run_id)
    write_json_atomic(args.out_json, ledger)

    if args.out_md:
        render_docs(read_json(args.out_json), args.out_md, args.details)
    print(f"[ledger] {args.out_json} {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
