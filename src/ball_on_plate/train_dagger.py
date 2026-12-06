"""One bounded DAgger round and independent development evaluation."""
import argparse
from collections import Counter
from pathlib import Path
import mujoco as mj
import numpy as np
import torch
from . import continuous,runtime as nominal
from .runtime import FOUNDATION,ScrewPlant
from .io import ASSETS,hash_file,read_json,write_json,load_config
from .policy import Feedforward,Learned,Network,cases,features

ROOT=ASSETS

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    source = torch.load(args.baseline/"checkpoint.pt",map_location="cpu",weights_only=True)
    assert source["dataset_sha256"]==hash_file(args.baseline/"dataset.npz")
    state = source["state"]
    policy = Network(state["mean"],state["scale"])
    policy.load_state_dict(state)
    policy.eval()
    cfg = load_config(nominal.CONFIG)
    model_path = ROOT/"ball.xml"
    assert hash_file(model_path)==read_json(args.baseline/"protocol.json")["source_model_sha256"]
    plant = ScrewPlant(mj.MjModel.from_xml_path(str(model_path)),load_config(FOUNDATION))
    selected = [c for c in cases() if c["split"]=="train" and
                c["scenario"] in ("fast","highest","disturbance")]
    write_json(args.output/"protocol.json",dict(selected=selected,source_checkpoint=hash_file(args.baseline/"checkpoint.pt"),
        teacher=dict(kp=16.,kd=8.),approach="autonomous learner visits states, then teacher labels saved states",
        scorer=continuous.SCORER,validation="development validation cases only",
        final_evaluation="new independent seed range 71000, one case per scenario"))
    torch.set_num_threads(2)
    xs,ys,records = [],[],[]
    for case in selected:
        row,trace = continuous.rollout(plant,cfg,case,"behavior-cloning",Learned(case,policy))
        teacher = Feedforward(case,16.,8.)
        labels = np.stack([teacher(torch.from_numpy(obs)).numpy() for obs in trace["policy_observations"]])
        xs.append(features(case,trace))
        ys.append(labels)
        dest = args.output/("dagger-"+case["id"]+".npz")
        np.savez_compressed(dest,**trace,teacher_actions=labels)
        records.append(dict(id=case["id"],classification=row["classification"],termination=row["termination"],
                            rows=len(labels),trace=dest.name,sha256=hash_file(dest)))
        print("dagger",case["id"],row["classification"],flush=True)
    with np.load(args.baseline/"dataset.npz") as d:
        tx = np.concatenate([d["train_x"],*xs])
        ty = np.concatenate([d["train_y"],*ys])
        vx = torch.from_numpy(d["validation_x"].copy())
        vy = torch.from_numpy(d["validation_y"].copy())
    np.savez_compressed(args.output/"dataset.npz",train_x=tx,train_y=ty,validation_x=vx.numpy(),validation_y=vy.numpy())
    torch.manual_seed(4801)
    optimizer = torch.optim.Adam(policy.parameters(),lr=.0002)
    tx,ty = torch.from_numpy(tx),torch.from_numpy(ty)
    best = float("inf")
    history = []
    for epoch in range(70):
        policy.train()
        for idx in torch.randperm(len(tx)).split(512):
            loss = (policy(tx[idx])-ty[idx]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        policy.eval()
        with torch.no_grad():
            val = (policy(vx)-vy).square().mean().item()
        history.append(dict(epoch=epoch+1,validation_mse=val))
        if val<best:
            best=val
            torch.save(dict(kind="figure-eight-bc-v1",state=policy.state_dict(),epoch=epoch+1,
                dataset_sha256=hash_file(args.output/"dataset.npz")),args.output/"checkpoint.pt")
    checkpoint = torch.load(args.output/"checkpoint.pt",map_location="cpu",weights_only=True)
    policy.load_state_dict(checkpoint["state"])
    policy.eval()
    write_json(args.output/"training.json",dict(history=history,records=records,best_validation_mse=best))
    tests = []
    for case in cases():
        if case["split"]!="test":
            continue
        seed = case["seed"]+1000
        rng = np.random.default_rng(seed)
        phase = case["start_phase_rad"]+.17
        goal = continuous.path(phase)
        item = dict(case,id=f"{case['scenario']}-{seed}",seed=seed,start_phase_rad=phase,
                    start_xy_m=(goal+rng.uniform(-.005,.005,2)).tolist(),goal_xy_m=goal.tolist())
        if "pulse" in item:
            start = item["pulse"]["start_tick"]
            direction = continuous.reference(item,start*.002)[1]
            direction /= np.linalg.norm(direction)
            item["pulse"] = dict(item["pulse"],force_xy_n=(.04*direction).tolist())
        tests.append(item)
    write_json(args.output/"test-cases.json",tests)
    rows = []
    for case in tests:
        row,trace = continuous.rollout(plant,cfg,case,"behavior-cloning",Learned(case,policy))
        dest = args.output/("policy-"+case["id"]+".npz")
        np.savez_compressed(dest,**trace)
        row.update(trace=dest.name,trace_sha256=hash_file(dest),expert_calls=0)
        rows.append(row)
        print("test",case["id"],row["classification"],round(row["metrics"]["rmse_m"]*1000,2),flush=True)
    write_json(args.output/"evaluation.json",dict(rows=rows,outcomes=dict(Counter(r["classification"] for r in rows)),
        checkpoint_sha256=hash_file(args.output/"checkpoint.pt")))

if __name__=='__main__':
    main()
