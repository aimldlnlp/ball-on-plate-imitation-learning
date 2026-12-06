"""Check bundled assets, all registered outcomes and selected raw trajectories."""

from collections import Counter
from pathlib import Path

import numpy as np

from .continuous import SCORER, score_trace
from .io import hash_file, read_json, verify_assets


def audit(results):
    verify_assets()
    results = Path(results)
    summary = read_json(results / "summary.json")
    protocol = read_json(results / "protocol.json")
    if hash_file(results / "protocol.json") != summary["protocol_sha256"]:
        raise ValueError("Original benchmark protocol hash differs")
    from .io import ASSETS
    if protocol['identity']['scorer'] != SCORER:
        raise ValueError('Scoring criteria differ from the original registered benchmark')
    for filename,key in [('ball.xml','model_sha256'),('checkpoint.pt','checkpoint_sha256'),
                         ('foundation.json','foundation_sha256'),('controller.json','nominal_sha256')]:
        if hash_file(ASSETS/filename) != protocol['identity'][key]:
            raise ValueError(f'Frozen experiment input differs: {filename}')
    cases = {case["id"]: case for case in read_json(ASSETS / "cases.json")}
    if hash_file(ASSETS / "cases.json") != protocol["cases_sha256"]:
        raise ValueError("Registered case manifest differs")
    rows = summary["episodes"]
    assert len(rows) == len({(r["id"], r["controller"]) for r in rows}) == 240
    totals = Counter(r["controller"] for r in rows if r["classification"] == "success")
    assert totals == {"teacher": 120, "behavior-cloning": 119}
    for item in read_json(results / "traces.json"):
        path = results.parent / item["path"]
        if hash_file(path) != item["sha256"]:
            raise ValueError(f"Recorded trace hash differs: {path}")
        row = next(r for r in rows if r["id"] == item["case"] and r["controller"] == "behavior-cloning")
        with np.load(path) as data:
            score = score_trace(cases[item["case"]], dict(data), row["termination"])
        assert score["classification"] == row["classification"]
        assert score["gates"] == row["gates"]
        for name, expected in row["metrics"].items():
            actual = score["metrics"][name]
            if expected is None:
                assert actual is None
            else:
                np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12, err_msg=name)
    print("Verified assets, 240 outcome records, and all 3 included raw trajectories.")
    return dict(registered_rollouts=240, raw_traces_checked=3, successes=dict(totals))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    audit(parser.parse_args().results)
