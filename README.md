# Ball-on-Plate Imitation Learning

A screw-actuated robot learns to track a figure-eight with a freely rolling ball by controlling the inclination of a plate. Built in MuJoCo with an analytical teacher, Behavior Cloning, and one DAgger round.

[![Watch the demonstration](media/preview.png)](media/demo.mp4)

**59 seconds · Native 1080p · 30 FPS**

The demonstration shows both screw transmissions, constant- and variable-speed tracking, a physical disturbance and recovery, and the actual failed trial. It includes one uninterrupted successful eight-second cycle. All experimental motion follows recorded simulation states at original speed; the soundtrack is original synthesized music.

## The control problem

The robot must keep the ball close to a continuously moving reference while accounting for inertia, changing speed, and actuator limits. Tilting the plate accelerates the ball; successful tracking also requires braking and changing direction at the right time.

Two screw-driven mechanisms control the plate's orthogonal tilt axes. Translating crossheads, rockers, and connecting rods expose the relationship between motor actuation and plate motion. The ball moves through physical contact with the plate.

## Learning and execution

1. **Build an analytical teacher.** A rolling-sphere model maps reference acceleration and position/velocity feedback to desired plate angles.
2. **Train with Behavior Cloning.** A compact neural policy learns from teacher demonstrations using measured state and the current reference, including its velocity and acceleration.
3. **Refine with DAgger.** One round adds teacher labels for states encountered during learner rollouts.
4. **Evaluate independently.** The learned policy runs in closed loop without calling the teacher.

Analytical and learned controllers share the same rate limiter, screw servo, MuJoCo plant, and evaluator. Control is state-based: no camera perception or reinforcement learning from scratch is used.

## Results

The frozen benchmark contains **240 rollouts**: 120 matched cases per controller, with 20 cases in each of six scenarios. Each analytical/learned pair starts from the same reset state. Success requires both trajectory tracking and final stabilization under the registered criteria.

| Scenario | Analytical control | Learned control |
|---|---:|---:|
| 24-second cycle | 20/20 | 20/20 |
| 16-second cycle | 20/20 | 20/20 |
| 12-second cycle | 20/20 | 20/20 |
| 8-second cycle | 20/20 | 19/20 |
| Variable speed | 20/20 | 20/20 |
| Disturbance recovery | 20/20 | 20/20 |
| **Total successful trials** | **120/120** | **119/120** |

The only learned-policy failure occurred in the eight-second-cycle scenario. The episode ended at **2.616 seconds** when ball/plate contact near the edge triggered the safety criterion. This recorded failure is shown in the video. The policy was not retuned to remove it.

Training and evaluation seeds are disjoint. These results apply to the frozen simulation and registered cases. The evaluation set has already been used; subsequent controller changes require a new independent evaluation.

## Getting started

Use **Python 3.12**. From the repository root, create an environment and install the package:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1` before running the same installation command.

Run the analytical and learned controllers on one registered case:

```bash
python -m ball_on_plate.evaluate --case highest-62300 --output outputs/example
```

The model, configurations, case manifest, and trained DAgger checkpoint are bundled with the package. Each command writes raw NPZ trajectories, per-episode outcomes, and a protocol recording input/source hashes and runtime versions. Use a fresh output directory for each run.

To reproduce the recorded learned-policy failure:

```bash
python -m ball_on_plate.evaluate --case highest-62301 --controller learned --output outputs/failure
```

To run all 120 registered cases with both controllers:

```bash
python -m ball_on_plate.evaluate --all --output outputs/full-evaluation
```

This produces 240 new rollouts on the already-evaluated case manifest. It is a reproduction, not a new unseen test set. The complete raw output can exceed 1 GB and is excluded from Git.

## Training

These commands reproduce the original CPU training workflow:

```bash
python -m ball_on_plate.train_bc outputs/bc
python -m ball_on_plate.train_dagger outputs/bc outputs/dagger
```

Behavior Cloning first collects physical teacher demonstrations and checks the expert gate. Training stops if a required demonstration fails. Normalization uses the training split; validation selects the checkpoint. DAgger adds teacher labels for learner-visited states from training cases, then evaluates separate development cases.

Training creates new checkpoints. The bundled, frozen checkpoint remains the one associated with the published 119/120 benchmark. Training commands start fresh; `checkpoint-last.pt` stores optimizer state, but a resume command is not provided.

## Verification and recorded evidence

```bash
python -m pytest -q
python -m ball_on_plate.audit
```

The audit verifies bundled asset hashes, all 240 recorded outcome records, and independently scores the three included raw trajectories: an eight-second success, the actual failure, and disturbance recovery. The other 237 raw trajectories are omitted to keep the repository compact; generate the complete set with the full evaluation command.

The portable runtime was checked against the original recorded experiment on both controllers for two registered cases. All four reproduced traces had identical timestamps, qpos, qvel, requested actions, ball positions, and reset states on the tested runtime. Numerical equivalence across different systems or graphics hardware is not guaranteed.

| Path | Contents |
|---|---|
| `src/ball_on_plate/continuous.py` | Figure-eight references, physical rollout engine, and scorer |
| `src/ball_on_plate/runtime.py` | Screw servo, measured state, contact checks, and shared rate limiter |
| `src/ball_on_plate/policy.py` | Analytical teacher, policy network, and feature contract |
| `src/ball_on_plate/train_bc.py` / `train_dagger.py` | Demonstration collection and imitation learning |
| `src/ball_on_plate/assets/` | Frozen physics, final visual assembly, meshes, configurations, cases, and checkpoint |
| `results/` | Original benchmark summary/protocol, selected raw traces, and package verification |
| `tests/` | Reference, contact/execution, inference, split, scorer, and training-gate checks |
| `media/` | Finished demonstration and preview |

The visual assembly is `src/ball_on_plate/assets/display.xml`; evaluation uses the original `ball.xml`. The display adds visual meshes with no collision masks and preserves the physical model. Both assemblies are included as assets.

## Demonstration integrity

- **Native rendering:** 1920 × 1080 at 30 FPS, rendered directly in MuJoCo and encoded as H.264 MP4 with stereo audio; approximately 7.59 MB.
- **Recorded behavior:** no motion retiming, scripted correction, or fabricated recovery. Reference curves, ball trails, and force indicators follow the reference and recorded telemetry.
- **Transparent outcome:** the video retains the real failure and distinguishes it from successful tracking.

## Stack

| Component | Tools |
|---|---|
| Physics and contact simulation | MuJoCo 3.14 |
| Analytical control and numerical computation | Python 3.12, NumPy, SciPy |
| Behavior Cloning and DAgger | PyTorch |
| Regression checks | pytest |

Physics, control evaluation, trajectory capture, and rendering are separate stages. Recorded rollouts and manifests retain outcomes, source timestamps, and integrity hashes.

## Scope and limitations

This project focuses on figure-eight tracking with a two-axis ball-on-plate mechanism. The screw transmissions use the registered simulated actuator and constraint model. Physical hardware performance and robustness beyond the evaluated conditions have not been established.

The repository contains the figure-eight implementation, the frozen checkpoint and model assets, recorded evidence, and the finished demonstration. Local experiment output, training checkpoints, caches, and internal planning documents are excluded through `.gitignore`.
