"""Unchanged screw servo, contact model and bounded physical execution."""
from dataclasses import dataclass
from types import SimpleNamespace
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from .io import ASSETS

FOUNDATION=ASSETS/'foundation.json'
CONFIG=ASSETS/'controller.json'
DT=.002
HEIGHT=.171
RADIUS=.101
ROD_LENGTH=.071
EYE_DROP=.015
LIMIT=np.deg2rad(72.)
RADIAL=np.array([[0.,1.,0.],[1.,0.,0.]])
AXES=np.array([[1.,0.,0.],[0.,1.,0.]])
SCREW_LEAD=.004
DRIVE_RADIUS=.02525
CONTROLLERS=('C0','C1')

def tray_coordinates(rotation, origin, origin_velocity, angular_velocity, ball, ball_velocity):
    """Adapt Robot Waiter's moving-frame position and velocity calculation."""
    position = rotation.T @ (ball - origin)
    velocity = rotation.T @ (ball_velocity - origin_velocity)
    return position, velocity - np.cross(rotation.T @ angular_velocity, position)


def orientation(roll_pitch):
    roll, pitch = roll_pitch
    return Rotation.from_euler("ZYX", [0., pitch, roll]).as_matrix()


class RateLimiter:
    def __init__(self, config):
        self.dt = config["physics_s"] * config["outer_ticks"]
        self.limit, self.rate_limit, self.acceleration = np.deg2rad(
            [config["angle_deg"], config["rate_deg_s"], config["accel_deg_s2"]])
        self.angle = np.zeros(2)
        self.rate = np.zeros(2)

    def advance(self, request):
        request = np.asarray(request, dtype=float)
        if request.shape != (2,) or not np.isfinite(request).all():
            raise ValueError("Expected two finite roll/pitch-rate commands")
        bounded = np.clip(request, -self.rate_limit, self.rate_limit)
        change = np.clip(bounded - self.rate, -self.acceleration*self.dt, self.acceleration*self.dt)
        next_angle = np.clip(self.angle + self.dt*(self.rate + change), -self.limit, self.limit)
        self.rate = (next_angle - self.angle) / self.dt
        self.angle = next_angle
        return self.angle.copy(), self.rate.copy()


def contact_state(model, data, ball, top):
    """The only authorized dynamic contact in this foundation is ball on tray top."""
    supported, normal_force, forbidden = False, 0., set()
    force = np.zeros(6)
    top_frame = data.geom_xmat[top].reshape(3, 3)
    top_surface = data.geom_xpos[top] + top_frame[:, 2] * model.geom_size[top, 2]
    for index, contact in enumerate(data.contact):
        if contact.dist > 0:
            continue
        a, b = map(int, contact.geom)
        on_top = (ball is not None and {a, b} == {ball, top}
                  and abs(contact.frame[:3] @ top_frame[:, 2]) > .9
                  and abs((contact.pos - top_surface) @ top_frame[:, 2]) < .002)
        if on_top:
            mj.mj_contactForce(model, data, index, force)
            supported |= force[0] > 1e-5
            normal_force += force[0]
        else:
            forbidden.add(tuple(sorted((model.geom(a).name or f"geom-{a}", model.geom(b).name or f"geom-{b}"))))
    return supported, normal_force, tuple(sorted(forbidden))


def geometry(ratio):
    pivots = RADIAL*(RADIUS-RADIUS/ratio)
    pivots[:,2] = HEIGHT-EYE_DROP-ROD_LENGTH
    return pivots, RADIAL*(RADIUS/ratio)


def inverse(ratio, roll_pitch):
    """Solve each fixed-length rod analytically on the branch through neutral."""
    pivots, spokes = geometry(ratio)
    anchors = (RADIAL*RADIUS-[0.,0.,EYE_DROP]) @ orientation(roll_pitch).T + [0.,0.,HEIGHT]
    delta = anchors-pivots
    u = np.einsum("ij,ij->i",delta,spokes)
    v = np.einsum("ij,ij->i",delta,np.cross(AXES,spokes))
    wanted = (np.sum(delta**2,axis=1)+np.sum(spokes**2,axis=1)-ROD_LENGTH**2)/2
    projection = wanted/np.hypot(u,v)
    if np.any(abs(projection)>=1):
        raise ValueError("Rod cannot close at the requested tray angles")
    angle = np.arctan2(v,u)-np.sign(np.cross(AXES,spokes)[:,2])*np.arccos(projection)
    if np.any(abs(angle)>LIMIT):
        raise ValueError("Rocker angle exceeds actuator workspace")
    return angle


def screw_lift(output_angle):
    # Cubic approximation to a slotted crank, valid only within its tested travel.
    return DRIVE_RADIUS*(output_angle-output_angle**3/6)


@dataclass
class Dwell:
    required_ticks: int
    ticks: int = 0

    def update(self, qualified):
        self.ticks = self.ticks + 1 if qualified else 0
        return self.ticks >= self.required_ticks


def control(controller, cfg, position, velocity, goal, angle, angle_limit):
    """Adapt Robot Waiter's rolling-sphere PD, with a shared two-axis rate interface."""
    if controller not in CONTROLLERS:
        raise ValueError(f"Unknown nominal controller: {controller}")
    p = cfg["kp_s2"] * (goal-position)
    damping = -cfg["c1_kd_s"]*velocity if controller == "C1" else np.zeros(2)
    ax, ay = p+damping
    desired = np.clip(np.array([-ay, ax]) / ((5/7)*9.81), -angle_limit, angle_limit)
    return (desired-angle)/cfg["tilt_time_constant_s"], p, damping


def reset_case(plant, case):
    plant.reset()
    model, data = plant.model, plant.data
    start = np.asarray(case["start_xy_m"], dtype=float)
    goal = np.asarray(case["goal_xy_m"], dtype=float)
    velocity = np.asarray(case["initial_velocity_xy_m_s"], dtype=float)
    bound = np.asarray(plant.config["tray_size_m"][:2])/2 - plant.config["ball_radius_m"]
    if (not np.isfinite(np.r_[start, goal, velocity]).all()
            or np.any(np.abs(start) >= bound) or np.any(np.abs(goal) >= bound)):
        raise ValueError("Case reset or target outside the supported tray interior")
    joint = model.joint("ball_free")
    q, v = joint.qposadr[0], joint.dofadr[0]
    radius = plant.config["ball_radius_m"]
    data.qpos[q:q+3] = plant.center + plant.rotation @ [*start, radius+.00015]
    data.qvel[v:v+3] = plant.rotation @ [*velocity, 0.]
    mj.mj_forward(model, data)


def _measured(self):
    model, data = self.model, self.data
    rotation = data.site_xmat[self.site].reshape(3, 3)
    angles = Rotation.from_matrix(self.rotation.T @ rotation).as_euler("ZYX")
    mj.mj_jacSite(model, data, self.linear_jac, self.angular_jac, self.site)
    velocity = self.linear_jac @ data.qvel
    angular = self.angular_jac @ data.qvel
    observation = {
        "center": data.site_xpos[self.site].copy(), "rotation": rotation.copy(),
        "angles": angles[[2, 1, 0]], "angular_velocity": angular,
    }
    if self.ball is not None:
        body = model.geom_bodyid[self.ball]
        twist = np.empty(6)
        mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_BODY, body, twist, 0)
        pos, vel = tray_coordinates(rotation, observation["center"], velocity, angular, data.xpos[body], twist[3:])
        observation.update(ball_position=pos, ball_velocity=vel, ball_spin_world=twist[:3].copy())
    return observation


class ScrewPlant:
    def __init__(self,model,config):
        self.input_joints = [model.joint(axis+"_screw") for axis in ("roll","pitch")]
        self.rocker_joints = [model.joint(axis+"_shaft") for axis in ("roll","pitch")]
        self.links = [(model.site(axis+"_tray").id,model.site(axis+"_rod_tip").id)
                      for axis in ("roll","pitch")]
        self.model,self.config,self.ratio = model,config,4
        self.data = mj.MjData(model)
        self.site = model.site("tray_frame").id
        self.top = model.geom("tray_top").id
        self.ball = model.geom("ball_shell").id
        self.linear_jac = np.zeros((3,model.nv))
        self.angular_jac = np.zeros_like(self.linear_jac)
        self.arm = SimpleNamespace(actuators=np.array([model.actuator(name).id for name in ("roll_motor","pitch_motor")]))
        self.reset()

    def reset(self):
        mj.mj_resetData(self.model,self.data)
        mj.mj_forward(self.model,self.data)
        self.center = self.data.site_xpos[self.site].copy()
        self.rotation = self.data.site_xmat[self.site].reshape(3,3).copy()
        self.limiter = RateLimiter(self.config)

    def servo(self,target):
        angles = Rotation.from_matrix(self.rotation.T @ target).as_euler("ZYX")[[2,1]]
        desired = screw_lift(inverse(self.ratio,angles))*2*np.pi/SCREW_LEAD
        channels = self.arm.actuators
        limits = self.model.actuator_ctrlrange[channels]
        applied = np.clip(desired,limits[:,0],limits[:,1])
        self.data.ctrl[channels] = applied
        return bool(np.any(applied!=desired)),False

    def measured(self):
        data = self.data
        row = _measured(self)
        rocker = np.array([data.qpos[joint.qposadr[0]] for joint in self.rocker_joints])
        motor = np.array([data.qpos[joint.qposadr[0]] for joint in self.input_joints])
        row.update(rocker_rad=rocker,input_rad=motor,
                   input_speed_rad_s=np.array([data.qvel[joint.dofadr[0]] for joint in self.input_joints]),
                   input_torque_nm=data.actuator_force[self.arm.actuators].copy(),
                   screw_residual_m=SCREW_LEAD/(2*np.pi)*motor-screw_lift(rocker),
                   closure_m=np.array([np.linalg.norm(data.site_xpos[a]-data.site_xpos[b])
                                       for a,b in self.links]),
                   solver_warnings=sum(w.number for w in data.warning))
        return row
