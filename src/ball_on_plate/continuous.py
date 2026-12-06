"""Registered figure-eight reference, rollout engine and unchanged scorer."""
import mujoco as mj
import numpy as np
import torch
from . import runtime as nominal
from .runtime import contact_state,orientation
from .io import observation

DT=.002
SCENARIOS={'slow':24.,'moderate':16.,'fast':12.,'highest':8.,'variable':16.,'disturbance':16.}
SCORER=dict(rmse_m=.015,peak_m=.030,tolerance_m=.015,fraction=.90,gate_half_width_m=.024,
            dwell_ticks=250,settling_s=4.,recovery_ticks=100,ambiguity_m=.002)
GATES=np.array([.125,.250,.375,.500,.625,.750,.875,.96])

def path(phase):
    return np.stack((.075*np.sin(phase), .045*np.sin(2*phase)), axis=-1)


def tangent(phase):
    return np.stack((.075*np.cos(phase), .090*np.cos(2*phase)), axis=-1)


def reference(case, t):
    """Integrate a raised-cosine speed ramp. Values are in SI and tray coordinates."""
    duration = case["duration_s"]
    ramp = .60
    t = np.clip(np.asarray(t, dtype=float), 0., duration)
    distance = np.minimum(t, duration-t)
    p = np.clip(distance/ramp, 0., 1.)
    integral = np.where(distance < ramp, .5*(distance-ramp*np.sin(np.pi*p)/np.pi),
                        distance-ramp/2)
    total = duration-ramp
    u = np.where(t <= duration/2, integral, total-integral)/total
    udot = .5*(1-np.cos(np.pi*p))/total
    uddot = np.where(distance < ramp, np.sign(duration/2-t)*.5*np.pi/ramp*np.sin(np.pi*p)/total, 0.)
    if case["scenario"] == "variable":
        old = u
        u = old-.35*np.sin(2*np.pi*old)/(2*np.pi)
        factor = 1-.35*np.cos(2*np.pi*old)
        uddot = factor*uddot+.35*2*np.pi*np.sin(2*np.pi*old)*udot**2
        udot *= factor
    direction = 2*np.pi*case["direction"]
    phase = case["start_phase_rad"]+direction*u
    first = tangent(phase)
    second = np.stack((-.075*np.sin(phase), -.18*np.sin(2*phase)), axis=-1)
    return path(phase), first*(direction*udot)[..., None], (
        second*(direction*udot)[..., None]**2+first*(direction*uddot)[..., None]), u


def gate_hits(case, positions, supported):
    phase = case["start_phase_rad"]+case["direction"]*2*np.pi*GATES
    centers, axes = path(phase), tangent(phase)*case["direction"]
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    hits = []
    for i, (before, after) in enumerate(zip(positions[:-1], positions[1:]), 1):
        if len(hits) == len(GATES):
            break
        gate = len(hits)
        center, axis = centers[gate], axes[gate]
        d0, d1 = (np.stack((before, after))-center) @ axis
        if d0 < 0 <= d1 and supported[i-1] and supported[i]:
            point = before+(after-before)*(-d0/(d1-d0))
            if np.linalg.norm(point-center) <= SCORER["gate_half_width_m"]:
                hits.append(i)
    return hits


def first_window(mask, ticks):
    if len(mask) < ticks:
        return None
    sums = np.r_[0, np.cumsum(mask, dtype=int)]
    candidates = np.flatnonzero(sums[ticks:]-sums[:-ticks] == ticks)
    return int(candidates[0]) if len(candidates) else None


def branch_metrics(case, time, position, hits):
    progress = np.linspace(0., 1., 513)
    curve = path(case["start_phase_rad"]+case["direction"]*2*np.pi*progress)
    segment = np.diff(curve, axis=0)
    scale = np.sum(segment**2, axis=1)
    mid = (progress[1:]+progress[:-1])/2
    gates = np.r_[0., GATES, 1.]
    active = np.searchsorted(hits, np.arange(len(time)), side="right")
    reference_t = np.arange(round(case["duration_s"]/DT)+1)*DT
    ref_progress = reference(case, reference_t)[3]
    cross, lag = [], []
    for start in range(0, len(time), 256):
        stop = min(start+256, len(time))
        xy = position[start:stop]
        displacement = xy[:, None]-curve[:-1]
        fraction = np.clip(np.einsum("ijk,jk->ij", displacement, segment)/scale, 0., 1.)
        distances = np.linalg.norm(displacement-fraction[..., None]*segment, axis=-1)
        low, high = gates[active[start:stop]], gates[active[start:stop]+1]
        valid = (mid >= low[:, None]-.07) & (mid <= high[:, None]+.07)
        pick = np.argmin(np.where(valid, distances, np.inf), axis=1)
        i = np.arange(len(xy))
        nearest = distances[i, pick]
        estimated = (pick+fraction[i, pick])/(len(progress)-1)
        competing = abs(mid-estimated[:, None])
        ambiguous = (np.linalg.norm(xy, axis=1) <= .006) & np.any(
            (competing > .35) & (competing < .65) & (distances <= nearest[:, None]+SCORER["ambiguity_m"]), axis=1)
        cross.extend(nearest)
        lag.extend(np.where(ambiguous, np.nan, time[start:stop]-np.interp(estimated, ref_progress, reference_t)))
    return np.asarray(cross), np.asarray(lag)


def cases(probe):
    result = []
    for group, (scenario, duration) in enumerate(SCENARIOS.items()):
        if probe and scenario not in ("slow", "highest", "disturbance"):
            continue
        for i in range(2 if probe else 20):
            seed = (60500 if probe else 62000)+group*100+i
            rng = np.random.default_rng(seed)
            phase = (i//2 % 5)*2*np.pi/5
            start_offset = rng.uniform(-.005, .005, 2)
            case = dict(id=f"{scenario}-{seed}", seed=seed, scenario=scenario, duration_s=duration,
                        start_phase_rad=phase, direction=1 if i%2==0 else -1,
                        start_xy_m=(path(phase)+start_offset).tolist(), goal_xy_m=path(phase).tolist(),
                        initial_velocity_xy_m_s=[0., 0.])
            if scenario == "disturbance":
                pulse_tick = round(duration*(.32+.04*(i//2%5))/DT)
                axis = reference(case, pulse_tick*DT)[1]
                axis /= np.linalg.norm(axis)
                if i//2%2:
                    axis = np.array([-axis[1], axis[0]])
                case["pulse"] = dict(start_tick=pulse_tick, end_tick=pulse_tick+40,
                                     force_xy_n=(.04*axis*(1 if i%4<2 else -1)).tolist())
            result.append(case)
    return result


def rollout(plant, cfg, case, controller, policy):
    nominal.reset_case(plant, case)
    m, d = plant.model, plant.data
    reset = np.r_[d.qpos, d.qvel, d.ctrl]
    outer, servo = plant.config["outer_ticks"], plant.config["servo_ticks"]
    lap = round(case["duration_s"]/DT)
    end = lap+round(SCORER["settling_s"]/DT)
    goals, velocity, acceleration, progress = reference(case, np.arange(end+1)*DT)
    edge = np.asarray(plant.config["tray_size_m"][:2])/2-plant.config["ball_radius_m"]
    limits = m.actuator_forcerange[plant.arm.actuators]
    angle = old_angle = np.zeros(2)
    previous_measured = None
    pulse = case.get("pulse", {})
    events = []
    rows, observations, actions = [], [], []
    dwell = nominal.Dwell(SCORER["dwell_ticks"])
    observed = plant.measured()
    initial_position = observed["ball_position"][:2].copy()
    unsupported = 0
    normal_limit = round(cfg["scorer"]["drop_unsupported_s"]/DT)
    termination = "timeout"
    ball_wrench = d.xfrc_applied[m.geom_bodyid[plant.ball]]
    for tick in range(end):
        if tick % outer == 0:
            old_angle = angle.copy()
            if controller == "analytical-pd":
                requested, _, _ = nominal.control("C1", cfg["controller"], observed["ball_position"][:2],
                    observed["ball_velocity"][:2], goals[tick], angle, plant.limiter.limit)
            else:
                measured = observed["angles"][:2]
                rate_measured = np.zeros(2) if previous_measured is None else (measured-previous_measured)/(outer*DT)
                previous_measured = measured.copy()
                obs = observation(observed["ball_position"][:2], observed["ball_velocity"][:2],
                                  goals[tick], measured, rate_measured, angle, plant.limiter.rate, edge)
                with torch.inference_mode():
                    requested = policy(torch.from_numpy(obs)).numpy()
                observations.append(obs)
                actions.append(requested.copy())
            if not np.isfinite(requested).all():
                termination = "invalid_action"
                break
            angle, applied = plant.limiter.advance(requested)
        if tick % servo == 0:
            mix = (tick % outer+servo)/outer
            servo_angle = old_angle+mix*(angle-old_angle)
            try:
                clipped, joint_limited = plant.servo(plant.rotation @ orientation(servo_angle))
            except ValueError:
                termination = "ik_abort"
                break
        if tick in (pulse.get("start_tick"), pulse.get("end_tick")):
            events.append(dict(kind="pulse_start" if tick==pulse["start_tick"] else "pulse_end", time_s=tick*DT))
        force = np.zeros(3)
        if pulse and pulse["start_tick"] <= tick < pulse["end_tick"]:
            force = plant.rotation @ [*pulse["force_xy_n"], 0.]
        ball_wrench[:3] = force
        try:
            mj.mj_step(m, d)
        finally:
            ball_wrench[:] = 0.
        mj.mj_forward(m, d)
        if not np.isfinite(np.r_[d.qpos, d.qvel, d.ctrl, d.actuator_force]).all():
            termination = "nonfinite"
            break
        observed = plant.measured()
        supported, normal, forbidden = contact_state(m, d, plant.ball, plant.top)
        unsupported = 0 if supported else unsupported+1
        xy = observed["ball_position"][:2]
        error = np.linalg.norm(xy-goals[tick+1])
        speed = np.linalg.norm(observed["ball_velocity"][:2])
        margin = np.min(edge-abs(xy))
        lost = (any("ball_shell" in pair and "floor" in pair for pair in forbidden)
                or (not supported and observed["ball_position"][2] < -cfg["scorer"]["drop_below_top_m"])
                or (margin < -2*plant.config["ball_radius_m"] and unsupported >= normal_limit))
        stopped = dwell.update(tick+1 > lap and supported and error <= .015 and speed <= .020 and not forbidden)
        actuator = d.actuator_force[plant.arm.actuators]
        rows.append(dict(time=(tick+1)*DT, qpos=d.qpos.copy(), qvel=d.qvel.copy(), goal=goals[tick+1],
            goal_velocity=velocity[tick+1], goal_acceleration=acceleration[tick+1], phase_progress=progress[tick+1],
            position_error=error, speed=speed, support=supported, normal_force=normal, edge_margin=margin,
            dwell_ticks=dwell.ticks, raw_rate=requested.copy(), applied_rate=applied.copy(),
            servo_angle=servo_angle.copy(), ball_external_force_world_n=force, control_clipped=clipped,
            joint_rate_limited=joint_limited, actuator_saturated=np.any((actuator<=limits[:,0]+1e-6)
                                                                      | (actuator>=limits[:,1]-1e-6)),
            **observed))
        if lost or forbidden:
            termination = "ball_loss" if lost else "collision"
            events.append(dict(kind=termination,time_s=(tick+1)*DT,pairs=forbidden))
            break
        if stopped:
            termination = "settled"
            break
    trace = {key: np.asarray([row[key] for row in rows]) for key in rows[0]} if rows else {}
    trace.update(reset_state=reset, initial_position=initial_position,
                 policy_observations=np.asarray(observations).reshape(-1,18),
                 policy_actions=np.asarray(actions).reshape(-1,2))
    score = score_trace(case, trace, termination)
    return dict(id=case["id"], scenario=case["scenario"], controller=controller, termination=termination,
                events=events, expert_calls=0, **score), trace


def score_trace(case, trace, termination):
    n = min(len(trace.get("time", [])), round(case["duration_s"]/DT))
    if not n:
        return dict(classification="failure", gates=0, full_horizon=False, metrics={})
    moving_time = np.r_[0., trace["time"][:n]]
    position = np.vstack((trace["initial_position"], trace["ball_position"][:n,:2]))
    supported = np.r_[False, trace["support"][:n]]
    hits = gate_hits(case, position, supported)
    cross, lag = branch_metrics(case, moving_time, position, hits)
    trace["gate_hit_ticks"] = np.asarray(hits, dtype=int)
    trace["cross_track_m"], trace["lag_s"] = cross[1:], lag[1:]
    error = trace["position_error"][:n]
    speed_error = trace["ball_velocity"][:n,:2]-trace["goal_velocity"][:n]
    metrics = dict(rmse_m=float(np.sqrt(np.mean(error**2))), peak_m=float(error.max()),
        within_fraction=float(np.mean(error<=SCORER["tolerance_m"])),
        cross_track_rmse_m=float(np.sqrt(np.mean(cross[1:]**2))),
        median_lag_s=float(np.nanmedian(lag[1:])) if np.isfinite(lag[1:]).any() else None,
        lag_coverage=float(np.isfinite(lag[1:]).mean()),
        velocity_rmse_m_s=float(np.sqrt(np.mean(np.sum(speed_error**2,axis=1)))),
        edge_margin_min_m=float(trace["edge_margin"].min()), peak_tilt_rad=float(abs(trace["angles"][:,:2]).max()),
        peak_tray_angular_velocity_rad_s=float(np.linalg.norm(trace["angular_velocity"],axis=1).max()),
        applied_rate_change_rms_rad_s2=float(np.sqrt(np.mean(np.diff(trace["applied_rate"],axis=0)**2))/DT)
            if len(trace["time"])>1 else 0.,
        actuator_saturated_fraction=float(trace["actuator_saturated"].mean()),
        limiter_fraction=float(np.any(abs(trace["raw_rate"]-trace["applied_rate"])>1e-8,axis=1).mean()),
        support_fraction=float(trace["support"].mean()), final_error_m=float(trace["position_error"][-1]),
        final_speed_m_s=float(trace["speed"][-1]), final_dwell_s=float(trace["dwell_ticks"][-1]*DT))
    if "pulse" in case:
        first = max(0, case["pulse"]["end_tick"]-1)
        index = first_window((error[first:]<=SCORER["tolerance_m"]) & trace["support"][first:n],
                             SCORER["recovery_ticks"])
        metrics["recovery_s"] = index*DT if index is not None else None
    passed = metrics["rmse_m"]<=SCORER["rmse_m"] and metrics["peak_m"]<=SCORER["peak_m"] \
        and metrics["within_fraction"]>=SCORER["fraction"]
    full = n==round(case["duration_s"]/DT)
    complete = full and len(hits)==len(GATES) and termination=="settled"
    classification = ("success" if passed else "partial") if complete else "failure"
    return dict(classification=classification, gates=len(hits), full_horizon=full, metrics=metrics)
