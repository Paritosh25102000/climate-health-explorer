"""Compare eval runs side by side.

  python evals/compare.py evals/results/*/summary.json            # print markdown
  python evals/compare.py evals/results/*/summary.json -o evals/COMPARISON.md

Runs are only comparable if they used the same tasks file (tasks_sha). Mismatches are flagged.
"""
import argparse
import json
from pathlib import Path


def pct(x):
    return "n/a" if x is None or x != x else f"{100 * x:.1f}%"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("summaries", nargs="+", type=Path)
    ap.add_argument("-o", "--out", type=Path)
    args = ap.parse_args(argv)

    runs = [json.loads(p.read_text()) for p in args.summaries]
    runs = [r for r in runs if r["meta"]["provider"] not in ("reference",)]
    if not runs:
        raise SystemExit("no model runs to compare (reference runs are skipped)")
    shas = {r["meta"]["tasks_sha"] for r in runs}
    k = min(r["meta"]["ks"][-1] for r in runs)

    head = ["Metric"] + [f"{r['meta']['provider']} / {r['meta']['model']}" for r in runs]
    rows = [
        ["Trial pass rate"] + [pct(r["overall"]["trial_pass_rate"]) for r in runs],
        [f"pass@{k}"] + [pct(r["overall"].get(f"pass@{k}")) for r in runs],
        [f"pass^{k}"] + [pct(r["overall"].get(f"pass^{k}")) for r in runs],
        ["Answerable, trial pass rate"] + [pct(r["answerable"]["trial_pass_rate"]) for r in runs],
        ["Over-refusal"] + [pct(r["over_refusal_rate"]) for r in runs],
        ["Under-refusal"] + [pct(r["under_refusal_rate"]) for r in runs],
        ["First attempt only"] + [pct(r.get("first_try_pass_rate")) for r in runs],
        ["Latency p50"] + [f"{r['latency_s']['p50']:.2f}s" if r.get("latency_s") else "n/a" for r in runs],
        ["Cost per run"] + [f"${r['cost_usd']:.4f}" if r.get("cost_usd") is not None else "n/a" for r in runs],
        ["Prompt version"] + [r["meta"].get("prompt_sha", "?") for r in runs],
    ]
    tags = sorted({t for r in runs for t in r["by_tag"]})
    for t in tags:
        rows.append([f"tag: {t}"] + [pct(r["by_tag"].get(t, {}).get("trial_pass_rate")) for r in runs])

    out = ["# Model comparison", ""]
    if len(shas) > 1:
        out += [f"**Warning:** runs used different task files ({', '.join(sorted(shas))}); numbers are not comparable.", ""]
    out += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    text = "\n".join(out) + "\n"
    if args.out:
        args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
