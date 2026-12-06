"""Collect gated demonstrations and train Behavior Cloning on CPU."""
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

def run(output):
    output.mkdir(parents=True,exist_ok=False)
    model_file = ROOT/"ball.xml"
    assert hash_file(model_file)==read_json(ROOT/"result.json")["model_sha256"]
    suite = cases()
    write_json(output/"protocol.json",dict(cases=suite,source_model_sha256=hash_file(model_file),
        teacher=dict(kp=16.,kd=8.),scorer=continuous.SCORER,
        success_gate="all train and validation expert trials succeed and settle",
        features="18 original observations plus current reference velocity and acceleration",
        action="requested roll/pitch rate rad/s",test_used_for_training=False))
    plant = ScrewPlant(mj.MjModel.from_xml_path(str(model_file)),load_config(FOUNDATION))
    config = load_config(nominal.CONFIG)
    torch.set_num_threads(2)
    demonstrations = []
    for case in suite:
        if case["split"]=="test":
            continue
        teacher = Feedforward(case,16.,8.)
        row,trace = continuous.rollout(plant,config,case,"behavior-cloning",teacher)
        dest = output/("expert-"+case["id"]+".npz")
        np.savez_compressed(dest,**trace)
        row.update(split=case["split"],trace=dest.name,trace_sha256=hash_file(dest))
        demonstrations.append(row)
        print("expert",case["id"],case["split"],row["classification"],round(row["metrics"]["rmse_m"]*1000,2),flush=True)
    write_json(output/"expert-results.json",dict(rows=demonstrations))
    if any(row["classification"]!="success" or row["termination"]!="settled" for row in demonstrations):
        print("Expert gate failed; training stopped.",flush=True)
        return
    arrays = {}
    for split in ("train","validation"):
        xs,ys = [],[]
        for case in suite:
            if case["split"]!=split:
                continue
            with np.load(output/("expert-"+case["id"]+".npz")) as f:
                xs.append(features(case,f))
                ys.append(f["policy_actions"])
        arrays[split] = (np.concatenate(xs),np.concatenate(ys))
    np.savez_compressed(output/"dataset.npz",train_x=arrays["train"][0],train_y=arrays["train"][1],
                        validation_x=arrays["validation"][0],validation_y=arrays["validation"][1])
    torch.manual_seed(3401)
    x,y = arrays["train"]
    mean,scale = x.mean(axis=0),np.maximum(x.std(axis=0),.001)
    network = Network(mean,scale)
    optimizer = torch.optim.Adam(network.parameters(),lr=.001)
    train_x,train_y = torch.from_numpy(x),torch.from_numpy(y)
    vx,vy = (torch.from_numpy(a) for a in arrays["validation"])
    best = float("inf")
    history = []
    for epoch in range(100):
        network.train()
        for idx in torch.randperm(len(train_x)).split(512):
            loss = (network(train_x[idx])-train_y[idx]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        network.eval()
        with torch.no_grad():
            val = (network(vx)-vy).square().mean().item()
        history.append(dict(epoch=epoch+1,validation_mse=val))
        if val<best:
            best=val
            torch.save(dict(kind="figure-eight-bc-v1",state=network.state_dict(),
                            dataset_sha256=hash_file(output/"dataset.npz"),epoch=epoch+1),
                       output/"checkpoint.pt")
        torch.save(dict(kind="figure-eight-resume-v1",state=network.state_dict(),
                        optimizer=optimizer.state_dict(),epoch=epoch+1,torch_rng=torch.get_rng_state(),
                        dataset_sha256=hash_file(output/"dataset.npz")),output/"checkpoint-last.pt")
    write_json(output/"training.json",dict(history=history,best_validation_mse=best))
    checkpoint = torch.load(output/"checkpoint.pt",map_location="cpu",weights_only=True)
    network.load_state_dict(checkpoint["state"])
    network.eval()
    rows = []
    for case in suite:
        if case["split"]!="test":
            continue
        policy = Learned(case,network)
        row,trace = continuous.rollout(plant,config,case,"behavior-cloning",policy)
        dest = output/("policy-"+case["id"]+".npz")
        np.savez_compressed(dest,**trace)
        row.update(trace=dest.name,trace_sha256=hash_file(dest),expert_calls=0)
        rows.append(row)
        print("policy",case["id"],row["classification"],row["gates"],round(row["metrics"]["rmse_m"]*1000,2),flush=True)
    write_json(output/"evaluation.json",dict(rows=rows,outcomes=dict(Counter(r["classification"] for r in rows)),
        checkpoint_sha256=hash_file(output/"checkpoint.pt")))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    run(parser.parse_args().output)
