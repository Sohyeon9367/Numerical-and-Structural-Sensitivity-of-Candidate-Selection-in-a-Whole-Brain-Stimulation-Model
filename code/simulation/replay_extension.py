"""Replay a matched stimulus and sham, or all 15 inputs for a D7 path."""
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

import stim_worker as sw
from batch_engine import simulate_batch
from engine import subject
from extension_features import features
from structural_connectivity import diagnostics

DATA = sw.D1.parent
HREF = -1.3773487643001447


def verify_inputs():
    catalog = pd.read_csv(sw.D1 / "candidate_dictionary_expanded.csv").set_index("protocol")
    for key, vector in sw.FIELDS.items():
        if sw.P[key]["kind"] == "sham":
            np.testing.assert_array_equal(vector, 0)
        else:
            actual = hashlib.sha256(vector.astype("<f8").tobytes()).hexdigest()
            if actual != catalog.loc[key, "input_sha256"]:
                raise ValueError(f"Input mismatch for {key}")
    checks = json.loads((DATA / "D3_structural_sensitivity/MATRIX_DIAGNOSTICS.json").read_text())
    for row in checks:
        group = row["group"]
        config = sw.config({"group": group, "mapping": "primary"})
        template, _, matrix, *_ = subject(config, group, row["index"], sw.C["population_seed"])
        if template != row["template"]:
            raise ValueError(f"Template mismatch for {group} {row['index']}")
        for key, value in diagnostics(matrix).items():
            if key in row:
                np.testing.assert_allclose(value, row[key], atol=1e-10, rtol=1e-10)
    print(f"Verified {len(sw.FIELDS)} inputs and {len(checks)} sets of matrix diagnostics.", flush=True)


def scores(task, values, sham):
    def change(f):
        return abs(f["baseline"] - HREF) - abs(f["online"] - HREF)

    def spectral(f):
        return change({k: v["log_theta_alpha"] for k, v in f["spectral"].items()})

    yield "spectral", spectral(values) - spectral(sham)
    for key, obs in values["measurement"].items():
        yield key, change(obs) - change(sham["measurement"][key])
    p = sw.P[task["protocol"]]
    if p["kind"] == "tACS" and p["frequency_hz"] in (10, 40):
        freq, roi = str(p["frequency_hz"]), p["sensor_roi"]
        def locking(f):
            x = f["locking"][freq]
            return x["online"][roi] - x["baseline"][roi]
        yield "locking_" + freq, locking(values) - locking(sham)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--person", default="HC:0", help="D7 virtual case, e.g. MCI:4")
    parser.add_argument("--rep", type=int, default=0, help="0-3 selection, 4-11 evaluation")
    parser.add_argument("--dt", type=float, default=0.5, choices=(0.125, 0.25, 0.5))
    parser.add_argument("--input", default="C03", help="S60 code in Table S2, or all")
    args = parser.parse_args()
    verify_inputs()
    d = pd.read_csv(DATA / "D7_benchmark_evaluation/per_task_scores.csv")
    selected = d[(d.person == args.person) & (d.rep == args.rep) & (d.dt_ms == args.dt)]
    if selected.empty:
        parser.error("This case, path and grid combination is absent from D7.")
    catalog = pd.read_csv(sw.D1 / "candidate_dictionary_expanded.csv").set_index("code")
    active = [k for k, p in sw.P.items() if p["kind"] != "sham"]
    if args.input != "all":
        if args.input not in catalog.index or catalog.loc[args.input, "protocol"] not in active:
            parser.error("Choose a single 60-s input, e.g. C03.")
        active = [catalog.loc[args.input, "protocol"]]
    keys = [sw.P[active[0]]["sham_id"], *active]
    group, index = args.person.split(":")
    tasks = [dict(group=group, index=int(index), rep=args.rep, dt_ms=args.dt,
                  noise_seed=sw.C["noise_seeds"][args.rep], mapping="primary", protocol=k)
             for k in keys]
    signals, meta = simulate_batch(tasks, duration=240.)
    if not (selected.template == meta["template"]).all():
        raise ValueError("The replay used a different virtual template.")
    observed = [features(y, t) for y, t in zip(signals, tasks)]
    errors = []
    for task, obs in zip(tasks, observed):
        expected = selected[selected.protocol == task["protocol"]].set_index("endpoint").score
        actual = dict(scores(task, obs, observed[0]))
        if set(actual) != set(expected.index):
            raise ValueError("Endpoint mismatch")
        for key, val in actual.items():
            errors.append(abs(val - expected[key]))
            np.testing.assert_allclose(val, expected[key], rtol=0, atol=1e-8,
                                       err_msg=f"{task['protocol']} {key}")
    print(f"Matched {len(errors)} scores for {len(keys)} inputs including sham. "
          f"Maximum absolute error {max(errors):.3g}.")


if __name__ == "__main__":
    main()
