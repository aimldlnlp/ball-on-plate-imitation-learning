"""Frozen teacher and 22-feature imitation policy with training case definitions."""
import numpy as np
import torch
from torch import nn
from . import continuous

class Feedforward:
    """Outer loop using the current reference derivatives, with no future samples."""

    def __init__(self,case,kp,kd):
        self.case,self.kp,self.kd = case,kp,kd
        self.tick = 0

    def __call__(self,observation):
        x = observation.numpy()
        _,velocity,acceleration,_ = continuous.reference(self.case,self.tick*.02)
        self.tick += 1
        desired_acceleration = acceleration+self.kp*(x[4:6]-x[:2])+self.kd*(velocity-x[2:4])
        desired_angle = np.clip(np.array([-desired_acceleration[1],desired_acceleration[0]])/((5/7)*9.81),
                                -np.deg2rad(10),np.deg2rad(10))
        return torch.from_numpy(((desired_angle-x[10:12])/.14).astype(np.float32))


class Network(nn.Module):
    def __init__(self,mean,scale):
        super().__init__()
        self.register_buffer("mean",torch.as_tensor(mean,dtype=torch.float32))
        self.register_buffer("scale",torch.as_tensor(scale,dtype=torch.float32))
        self.layers = nn.Sequential(nn.Linear(22,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(128,2))

    def forward(self,x):
        return self.layers((x-self.mean)/self.scale)


class Learned:
    def __init__(self,case,network):
        self.case,self.network,self.tick = case,network,0

    def __call__(self,observation):
        _,v,a,_ = continuous.reference(self.case,self.tick*.02)
        self.tick += 1
        features = np.concatenate((observation.numpy(),v,a)).astype(np.float32)
        return self.network(torch.from_numpy(features))


def cases():
    result = []
    for group,(scenario,duration) in enumerate(continuous.SCENARIOS.items()):
        for i in range(5):
            seed = 70000+group*100+i
            rng = np.random.default_rng(seed)
            phase = (i+.25)*2*np.pi/5
            goal = continuous.path(phase)
            case = dict(id=f"{scenario}-{seed}",seed=seed,scenario=scenario,duration_s=duration,
                start_phase_rad=phase,direction=1 if i%2==0 else -1,
                start_xy_m=(goal+rng.uniform(-.005,.005,2)).tolist(),goal_xy_m=goal.tolist(),
                initial_velocity_xy_m_s=[0.,0.],split=("train" if i<3 else "validation" if i==3 else "test"))
            if scenario=="disturbance":
                start = round(duration*(.32+.04*(i%3))/.002)
                axis = continuous.reference(case,start*.002)[1]
                axis /= np.linalg.norm(axis)
                if i%2:
                    axis = np.array([-axis[1],axis[0]])
                case["pulse"] = dict(start_tick=start,end_tick=start+40,force_xy_n=(.04*axis).tolist())
            result.append(case)
    return result


def features(case,trace):
    obs = trace["policy_observations"]
    _,velocity,acceleration,_ = continuous.reference(case,np.arange(len(obs))*.02)
    return np.concatenate((obs,velocity,acceleration),axis=1).astype(np.float32)
