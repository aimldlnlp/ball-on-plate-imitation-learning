"""Evaluate the frozen controllers on registered figure-eight cases."""

import argparse
from collections import Counter
from pathlib import Path
import platform

import mujoco as mj
import numpy as np
import torch

from . import continuous
from .io import ASSETS, hash_file, load_config, read_json, verify_assets, write_json
from .policy import Feedforward, Learned, Network
from .runtime import CONFIG, FOUNDATION, ScrewPlant


def load_network(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("kind") != "figure-eight-bc-v1":
        raise ValueError("Expected a figure-eight inference checkpoint")
    state = saved["state"]
    network = Network(state["mean"], state["scale"])
    network.load_state_dict(state)
    network.eval()
    if not all(torch.isfinite(value).all() for value in network.state_dict().values()):
        raise ValueError("Non-finite policy parameter")
    return network


def run(output, *, case_ids=None, all_cases=False, controller="both", checkpoint=None):
    verify_assets()
    registered = read_json(ASSETS / "cases.json")
    wanted = set(case_ids or ["highest-62300"])
    if not all_cases and wanted - {case["id"] for case in registered}:
        raise ValueError(f"Unknown registered cases: {sorted(wanted - {case['id'] for case in registered})}")
    suite = registered if all_cases else [case for case in registered if case["id"] in wanted]
    if controller not in ("analytical", "learned", "both"):
        raise ValueError("Choose analytical, learned or both")
    checkpoint = Path(checkpoint) if checkpoint else ASSETS / "checkpoint.pt"
    torch.set_num_threads(1)
    network = load_network(checkpoint) if controller != "analytical" else None
    plant = ScrewPlant(mj.MjModel.from_xml_path(str(ASSETS / "ball.xml")), load_config(FOUNDATION))
    config = load_config(CONFIG)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "episodes").mkdir()
    labels = ("teacher", "behavior-cloning") if controller == "both" else (
        "teacher" if controller == "analytical" else "behavior-cloning",)
    write_json(output / "protocol.json", dict(
        model_sha256=hash_file(ASSETS / "ball.xml"),
        checkpoint_sha256=hash_file(checkpoint) if network is not None else None,
        foundation_sha256=hash_file(FOUNDATION), controller_config_sha256=hash_file(CONFIG),
        sources_sha256={p.name: hash_file(p) for p in Path(__file__).parent.glob("*.py")},
        cases=suite, controllers=labels, scorer=continuous.SCORER,
        python=platform.python_version(), mujoco=mj.__version__, numpy=np.__version__, torch=str(torch.__version__),
        scope="Reproduction on previously evaluated registered cases, not a new unseen test set."))
    protocol_hash = hash_file(output / "protocol.json")
    rows = []
    for case in suite:
        reset = None
        for label in labels:
            policy = Feedforward(case, 16., 8.) if label == "teacher" else Learned(case, network)
            row, trace = continuous.rollout(plant, config, case, "behavior-cloning", policy)
            if reset is not None:
                np.testing.assert_array_equal(reset, trace["reset_state"])
            reset = trace["reset_state"].copy()
            path = output / "episodes" / f"{case['id']}-{label}.npz"
            np.savez_compressed(path, **trace)
            row.update(controller=label, expert_calls=policy.tick if label == "teacher" else 0,
                       trace=path.relative_to(output).as_posix(), trace_sha256=hash_file(path),
                       protocol_sha256=protocol_hash)
            write_json(path.with_suffix(".json"), row)
            rows.append(row)
            print(case["id"], label, row["classification"], row["termination"], flush=True)
    groups = {scenario: {label: dict(Counter(
        row["classification"] for row in rows if row["scenario"] == scenario and row["controller"] == label))
        for label in labels} for scenario in dict.fromkeys(case["scenario"] for case in suite)}
    write_json(output / "summary.json", dict(attempted=len(rows), groups=groups, episodes=rows,
                                             protocol_sha256=protocol_hash))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--case", action="append", dest="case_ids", help="Repeat to select several registered IDs")
    selection.add_argument("--all", action="store_true", dest="all_cases", help="All 120 registered cases")
    parser.add_argument("--controller", choices=("analytical", "learned", "both"), default="both")
    parser.add_argument("--checkpoint", type=Path, help="Alternative compatible inference checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="A fresh directory; existing runs are preserved")
    args = parser.parse_args()
    run(args.output, case_ids=args.case_ids, all_cases=args.all_cases,
        controller=args.controller, checkpoint=args.checkpoint)


if __name__ == "__main__":
    main()
