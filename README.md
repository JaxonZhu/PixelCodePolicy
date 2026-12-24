<h1 align="center">Pixel Code Policy</h1>

<p align="center"><strong>Discovering Simple Visuomotor Programs from Demonstrations</strong></p>

<p align="center">
  <a href="https://jianghanxiao.github.io/">Hanxiao Jiang</a><sup>1,2*</sup>,
  <a href="https://hchenhao.github.io/">Chenhao Hong</a><sup>1*</sup>,
  <a href="https://quincy-u.github.io/">Qinxi Yu</a><sup>2</sup>,
  <a href="https://www.linkedin.com/in/yuwen-gong-1b8a33290/">Yuwen Gong</a><sup>1</sup>,
  <a href="https://shenlong.web.illinois.edu/">Shenlong Wang</a><sup>2</sup>,
  <a href="https://yunzhuli.github.io/">Yunzhu Li</a><sup>1</sup>
</p>

<p align="center">
  <sup>1</sup>Columbia University &nbsp;&nbsp; <sup>2</sup>University of Illinois Urbana-Champaign &nbsp;&nbsp; <sup>*</sup>Equal contribution
</p>

<p align="center">
  <a href="https://jianghanxiao.github.io/pixel-code-policy/"><img src="https://img.shields.io/badge/Project-Website-1f6feb?style=for-the-badge" alt="Project website"></a>
  <a href="https://jianghanxiao.github.io/pixel-code-policy/assets/files/pixel_code_policy.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b?style=for-the-badge" alt="Paper PDF"></a>
  <a href="https://arxiv.org/abs/2611.40331"><img src="https://img.shields.io/badge/arXiv-2611.40331-b31b1b?style=for-the-badge" alt="arXiv"></a>
  <a href="prompt/pixel_code_policy_prompt.md"><img src="https://img.shields.io/badge/Prompt-One%20for%20every%20task-0f766e?style=for-the-badge" alt="The prompt"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Inference-No%20neural%20network-7c3aed?style=flat-square" alt="No neural network at inference">
  <img src="https://img.shields.io/badge/Policy%20call-%3C19%20ms%20on%20a%20CPU-0f766e?style=flat-square" alt="Less than 19 ms per call on a CPU">
  <img src="https://img.shields.io/badge/Real%20world-16%20tasks-f59e0b?style=flat-square" alt="16 real-world tasks">
  <img src="https://img.shields.io/badge/RoboTwin%202.0-all%2050%20tasks-f59e0b?style=flat-square" alt="All 50 RoboTwin 2.0 tasks">
</p>

<p align="center">
  <code>50 demonstrations</code> &nbsp;→&nbsp; <code>coding agent + one prompt</code> &nbsp;→&nbsp; <code>visuomotor policy as plain Python</code>
</p>

https://github.com/user-attachments/assets/09ac9fc2-1d8f-492d-9a87-0f3cc5d27369

## Why Pixel Code Policy

> [!TIP]
> A coding agent reads the demonstrations of a task and writes the entire visuomotor policy as code. No training
> code, no task-specific instruction, no hidden tricks: **one task-agnostic prompt, your demonstrations, three
> parallel runs.** The resulting policies run without any neural network.

<table>
  <tr>
    <td width="33%" align="center" valign="top">
      <h3>👁️ Perceive</h3>
      <sub>Task-relevant features computed directly from RGB pixels, such as colours, templates, silhouettes and optical flow.</sub>
    </td>
    <td width="33%" align="center" valign="top">
      <h3>🦾 Move</h3>
      <sub>Fine-grained robot motions fitted to the demonstrations and adapted to what the robot sees.</sub>
    </td>
    <td width="33%" align="center" valign="top">
      <h3>🧭 Plan</h3>
      <sub>Task logic and internal memory: check outcomes, remember hidden objects, try again after a miss.</sub>
    </td>
  </tr>
</table>

<p align="center">
  <a href="#use-it-on-your-own-demonstrations">Use it on your own data</a> &nbsp;·&nbsp;
  <a href="#what-a-generated-policy-contains">What a policy contains</a> &nbsp;·&nbsp;
  <a href="#released-policies">Released policies</a> &nbsp;·&nbsp;
  <a href="#run-a-released-policy">Run a policy</a> &nbsp;·&nbsp;
  <a href="#repository-layout">Layout</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

## News

- **[2026-12]** 📦 **Code for the simulated tasks.** The final Pixel Code Policies of ping-pong juggling, pen spinning, in-hand cube rotation, Push-T and Dex-S0 spray painting are in [`sim_tasks/`](sim_tasks): code and fitted parameters, one folder per task. The simulation setup Claude explored them in, with install steps and the commands that reproduce the reported numbers, is in [`claude_exploration_setup/`](claude_exploration_setup).
- **[2026-12]** 🚀 **Pushing Pixel Code Policy to the limit.** Two harder tasks with the same prompt, still with no neural network at inference time. **Ping-pong ball juggling with random kicks** (Franka arm with a paddle, MuJoCo): from two camera images, the code sends 16-step action chunks of paddle poses at 50 Hz and keeps the ball up for 20 s in all 100 test episodes, each with about six random kicks that never appear in its demonstrations (replaying the most similar demonstration without cameras succeeds in 1%, even without kicks). **Pen spinning** (Wuji Hand 2, wuji-mjlab): the code outputs all 20 finger joint angles, 50 times a second, and finishes the 19-second spinning routine in 85% of 200 episodes with a new pen size, mass and friction, against 97% for the released RL policy it learned from. Both in simulation. We can't stop playing with it 🤯 Try it with your Claude on your own tasks! If there's a task you'd love to see and you can get demonstrations for it, feel free to ping us 🙌 ▶ [Video](assets/news/pcp_juggle_pen.mp4) · Code: [juggling](sim_tasks/ping_pong_juggling), [pen spinning](sim_tasks/pen_spinning)
  <br><a href="assets/news/pcp_juggle_pen.mp4"><img src="assets/news/pcp_juggle_pen.gif" alt="Two simulations side by side: a robot arm with a round paddle keeps a ping-pong ball bouncing while arrows mark random kicks to the ball, and a robot hand spins a pen. Under each, counters and the two camera images the code reads." width="100%"></a>
- **[2026-12]** 🧪 **One prompt, two new tasks.** We let Claude explore Pixel Code Policy on new tasks by itself, with the same prompt and no task description. **In-hand cube rotation** (LEAP hand, MuJoCo Playground): Claude distilled an RL policy into pure code that runs on a CPU and outputs all 16 joint angles, 20 times a second; it keeps the cube spinning (at least two turns in 20 s, no drop) in 89.5% of 200 episodes, against 97.5% for the RL expert it learned from. **Push-T**: from the same 206 human demonstrations and the same 96×96 image as Diffusion Policy, 99.0% success over 500 episodes, against 65.4% for Diffusion Policy (LeRobot's reported result). Both in simulation. Things are becoming interesting! ▶ Videos: [cube rotation](assets/news/pcp_leap_rotate.mp4) · [Push-T](assets/news/pcp_pusht.mp4) · Code: [cube rotation](sim_tasks/cube_rotation), [Push-T](sim_tasks/push_t)
  <br><a href="assets/news/pcp_leap_rotate.mp4"><img src="assets/news/pcp_leap_rotate.gif" alt="A simulated four-finger robot hand, palm up, spins a lettered cube; a side panel shows the 16 joint angles the code outputs for the next 0.8 s and the total angle the cube has turned." width="49%"></a> <a href="assets/news/pcp_pusht.mp4"><img src="assets/news/pcp_pusht.gif" alt="Push-T in simulation: a pusher disc moves a grey T block onto the green T target; a side panel shows the 96x96 image the policy sees and the share of the target covered." width="49%"></a>
- **[2026-12]** 🖐️ **Pixel Code Policy on a dexterous hand.** Building on the amazing [Dex-S0](https://arxiv.org/abs/2611.38281) framework, Claude adapted its low-level controller into a Pixel Code Policy version: the code itself outputs all 22 hand joint angles. On spray graffiti in simulation (16 perturbation settings × 10 unseen scenes), it succeeds 90% of the time when the high-level plan is perturbed, against 27% when that plan is executed as is. More is coming for Pixel Code Policy, stay tuned! ▶ [Full video](assets/news/pcp_dexs0_spray.mp4) · Code: [spray painting](sim_tasks/dex_s0_spray)
  <br><a href="assets/news/pcp_dexs0_spray.mp4"><img src="assets/news/pcp_dexs0_spray.gif" alt="A simulated dexterous hand with a high-level plan that is 5 cm off. Executed as is, the hand knocks the spray can over; with Pixel Code Policy, it grasps the can and paints the circle." width="100%"></a>
- **[2026-12]** Released the prompt, the real-world policies and the RoboTwin 2.0 policies for all 50 tasks.
- **[2026-11]** Paper on [arXiv](https://arxiv.org/abs/2611.40331).

## Set up the project

With uv installed, run `uv sync --locked` from the repository root. uv uses the
Python version in `.python-version` and creates `.venv` with the dependencies in
`uv.lock`. Run the repository tools with `uv run`. You can also activate `.venv`
to use the `python` commands in individual task READMEs.

The simulator reproduction recipes use the separate environments described in
[`claude_exploration_setup/`](claude_exploration_setup).

## Use it on your own demonstrations

<p align="center">
  <img src="assets/how_it_works.gif" alt="Demonstrations and one prompt go in; policy.py comes out" width="100%">
</p>

The whole workflow is four steps. The agent never runs the robot or a simulator while it writes the policy.

### 1. Record demonstrations in our format

We record 50 demonstrations per task at 15 Hz and store them in one Zarr directory. Every row is one time step;
all arrays have the same number of rows, and the episodes are stored one after another.

```text
my_task.zarr/
├── data/
│   ├── head_camera     uint8    [T, 240, 320, 3]  head RGB camera (required)
│   ├── wrist_1_camera  uint8    [T, 240, 320, 3]  wrist RGB camera (optional)
│   ├── wrist_2_camera  uint8    [T, 240, 320, 3]  wrist RGB camera (optional)
│   ├── state           float32  [T, 16]           measured robot state at this step
│   └── action          float32  [T, 16]           commanded end-effector target
└── meta/
    └── episode_ends    int64    [N]               end row of each episode
```

The default `state` and `action` layout is RAW16 for two arms.

```text
[left x, y, z,  left qw, qx, qy, qz,  left gripper,
 right x, y, z, right qw, qx, qy, qz, right gripper]
```

Positions are absolute end-effector positions in metres, orientations are unit quaternions in wxyz order, and
grippers are mapped to [0, 1]. Images may also be stored channel-first (`[T, 3, 240, 320]`). An optional
`episodes` attribute on the root group lists episode names. A minimal writer:

```python
import numpy as np, zarr

root = zarr.open_group("my_task.zarr", mode="w")
data, meta = root.require_group("data"), root.require_group("meta")
data["head_camera"] = head_rgb          # uint8 [T, 240, 320, 3], all episodes concatenated
data["wrist_1_camera"] = wrist_rgb      # optional
data["state"] = measured_state          # float32 [T, 16]
data["action"] = commanded_action       # float32 [T, 16]
meta["episode_ends"] = np.cumsum(episode_lengths)
```

[`pixel_policy/demonstrations.py`](pixel_policy/demonstrations.py) is the reader the agent uses. Check your file
with it before starting the agent:

```python
from pixel_policy.demonstrations import iter_episodes
for episode in iter_episodes("my_task.zarr"):
    print(episode.id, len(episode.rgb), episode.actions.shape, list(episode.rgb_views))
```

To convert RoboManipBaselines episodes into this format, run:

```bash
uv run scripts/convert_rmb_to_zarr.py /data/rmb_episodes /data/my_task.zarr
```

#### Unitree H1-2 right arm and hand

For H1-2 LeRobot v3.0 recordings with a head camera and a right wrist camera, run

```bash
uv run --frozen --with pyarrow==18.1.0 scripts/convert_h1_2_to_zarr.py \
    /data/h1_2_vla_task12 /data/h1_2_vla_task12_right_urdf.zarr --target next-state
```

Both conversion and verification read `h1_2.urdf` from the dataset root when
present. Use `--urdf FILE` to select another H1-2 description. The converter
records the local URDF checksum and the feature-to-joint mapping in the Zarr
attributes. Without a local URDF, both scripts use Unitree's model at
`743b282f`. Verify the stored poses against Pinocchio with

```bash
uv run --python 3.11 scripts/verify_h1_2_fk.py \
    /data/h1_2_vla_task12 /data/h1_2_vla_task12_right_urdf.zarr
```

The project URDF uses `right_elbow_pitch_joint` and `right_elbow_roll_joint`
for `RightElbow.q` and `RightWristRoll.q`, respectively. Its wrist pitch
offset is 85 mm. The built-in model uses 87 mm.

The `h1_2_right` layout stores `state` and `action` as float32 arrays of shape
`[T, 13]`. The first seven values are the right wrist yaw frame relative to the
pelvis (xyz in metres, unit wxyz quaternion). The remaining six are the original
Inspire positions in order of pinky, ring, middle, index, thumb bend and thumb
rotation. Camera keys are `head` and `wrist_2`.

Use `--target next-state` for recordings that duplicate measured states as actions.
It pairs each image with the next measured target and drops each episode's last
image. Use `--target recorded` to keep the recorded action at each step.
Set `"action_layout": "h1_2_right"` and `"robot_state_mode": "current"` in
the policy manifest. A 16-step prediction has shape `[16, 13]`.

### 2. Use our prompt as it is

Use [`prompt/pixel_code_policy_prompt.md`](prompt/pixel_code_policy_prompt.md) for every task, without changing it
and without describing the task. Only two lines need filling in: where the demonstrations are and where to write the
policy. This script fills them in and appends the [technical interface](prompt/technical_interface.md):

```bash
mkdir -p runs/my_task
for i in 1 2 3; do
  uv run scripts/make_task_prompt.py \
      --demonstrations /data/my_task.zarr \
      --output runs/my_task/candidate_$i > runs/my_task/prompt_$i.md
done
```

### 3. Run three coding agents in parallel

Start three independent sessions of your coding agent in this repository, at the same time, and give session *i*
the contents of `runs/my_task/prompt_i.md`. Each session writes one complete policy into its own folder:
`policy.py`, `fit.py`, fitted parameters, `manifest.json`, `fit_report.json` and a `README.md`
(see [what a generated policy contains](#what-a-generated-policy-contains)). While writing, the
agent fits the parameters on part of the demonstrations and checks its visual features and motions on held-out ones.

We used GPT-6.1 Sol in Ultra mode as the coding agent (GPT-6.2 Sol for Toast Preparation, with the same prompt).
Across our 13 ALOHA tasks, writing the selected program took 3.8 hours and 112 million tokens on average.

### 4. Pick the best of the three with validation rollouts

```bash
uv run scripts/run_policy.py runs/my_task/candidate_1   # does the candidate load and answer?
```

Roll out each candidate a few times on the robot or in simulation (on RoboTwin we used five validation seeds that do
not overlap with the test seeds). Keep the candidate with the most successes and deploy it as it is, with no further
code change. That is the whole recipe.

## What a generated policy contains

Every released policy is one folder, for example
[`real_world/towel_folding/policy`](real_world/towel_folding/policy). It holds the files the policy runs with:

| File | What it is |
| --- | --- |
| `policy.py` (and its local modules) | The policy: plain Python using NumPy, OpenCV and SciPy. `load_policy(bundle_dir)` returns an object with `reset()`, `predict(observation, horizon=16)`, `on_action_issued(action)` and `get_debug_state()`. |
| `parameters.npz` and JSON files | The fitted parameters and configuration that `policy.py` loads: every number that comes from the demonstrations. |
| `manifest.json` | The interface (cameras, robot state) and the SHA-256 hash of every fitted file; the policy checks them when it loads. |

While writing a policy, the agent also writes `fit.py`, which computes the parameters from the demonstrations, and
reports from its offline checks on held-out demonstrations. The released folders keep only the files the policy runs
with; each task README lists them.

### Inside `policy.py`

Every call to `predict` runs three parts:

1. **Perceive** computes the visual features the motions need directly from the RGB images, with classical vision:
   colour segmentation, template matching, contours, principal component analysis, optical flow.
2. **Plan** decides which step of the task is running, checks whether the last step had its expected outcome, and
   keeps a memory of earlier observations, such as where a covered doll is or which cup hides the ball.
3. **Move** generates the next 16 end-effector targets of the current step from the features and the measured robot
   state.

### The fitted parameters

The code says how to perceive, plan and move; the numbers come from the demonstrations.

* **Perception**: colour ranges, image templates, background images, and calibrations from image positions to robot
  positions.
* **Motion**: the robot motion of every step, fitted in one of three ways:
  * *regression*: a ridge regression from the visual features and robot state to the whole motion of the step;
  * *blending*: an average of the demonstrated motions, weighted towards the demonstrations whose features are closest
    to the current scene;
  * *geometric adaptation*: a demonstrated motion, moved to where the object is now.
* **Task logic**: step durations and boundaries, gripper timing, and the thresholds that decide whether a step
  succeeded.

Two of the released policies, as examples:

| | [Towel Folding](real_world/towel_folding/policy) | [Small-pin Insertion](real_world/small_pin_insertion/policy) |
| --- | --- | --- |
| Perception | `color` in `parameters.json`: the HSV range and image region that segment the towel. The program takes the towel's outline (corners, centre, size) from the segmented region. | `fixture_template`: an image template matched to find the fixture with the hole. The pin is found by colour and shape, and its axis by principal component analysis. `camera_matrix` and `calibration_coefficients` map image positions to robot positions. |
| Motion | Regression, one per step: `s0_coefficient` to `s4_coefficient` (36 × 1057, with `intercept`, `mean` and `scale`). The 36 inputs are the towel outline now and at the start plus both gripper positions; the outputs are the step's 65 end-effector targets, its duration and its starting robot state. `s*_x` and `s*_y` keep every demonstration's inputs and outputs: when a scene lies outside the range the regression was fitted on, the program follows the nearest demonstration instead. | Geometric adaptation: `actions` (16,544 × 16) holds the demonstrated end-effector targets. The program picks the arm from the side of the table the pin is on, takes the demonstration whose pin position is closest (`initial_features`), and moves that demonstration's grasp to the observed pin. |
| Task logic | `effects`: how much the towel outline changes, relative to the start, after each step in the demonstrations; the program checks it to confirm a fold. `duration_support`: the range of step durations seen in the demonstrations. | `empty_template` and `occupied_template`: how the hole looks empty and with the pin in it; with the thresholds `effect_distance_max` and `effect_margin_min` they confirm the insertion. `boundaries`, `grasp_rows`, `release_rows`: where each step, grasp and release happen in every demonstration. |

## Released policies

### Real world

<details open>
<summary>14 of the 16 real-world tasks, each chosen from three candidates by validation trials.</summary>

| Task | Capabilities | Runtime code |
| --- | --- | :---: |
| [Small-pin Insertion](real_world/small_pin_insertion) | precision | [764 lines](real_world/small_pin_insertion/policy/policy.py) |
| [Battery Insertion](real_world/battery_insertion) | precision | [372 lines](real_world/battery_insertion/policy/policy.py) |
| [Mahjong Matching](real_world/mahjong_matching) | precision | [496 lines](real_world/mahjong_matching/policy/policy.py) |
| [Nested-doll Assembly](real_world/nested_doll_assembly) | precision, dual-arm, memory | [412 lines](real_world/nested_doll_assembly/policy/policy.py) |
| [Towel Folding](real_world/towel_folding) | deformable objects, dual-arm | [276 lines](real_world/towel_folding/policy/policy.py) |
| [Garment Folding](real_world/garment_folding) | deformable objects, dual-arm | [301 lines](real_world/garment_folding/policy/policy.py) |
| [Rubik’s Cube Rotation](real_world/rubiks_cube_rotation) | precision, dual-arm | [389 lines](real_world/rubiks_cube_rotation/policy/policy.py) |
| [Toy Packing](real_world/toy_packing) | deformable objects, dual-arm | [502 lines](real_world/toy_packing/policy/policy.py) |
| [Screwdriver Handover](real_world/screwdriver_handover) | dual-arm | [1119 lines](real_world/screwdriver_handover/policy/policy.py) |
| [Whiteboard Erasing](real_world/whiteboard_erasing) | dual-arm, tool use | [1106 lines](real_world/whiteboard_erasing/policy/policy.py) |
| [Toast Preparation](real_world/toast_preparation) | deformable objects, dual-arm, long-horizon | [344 lines](real_world/toast_preparation/policy/policy.py) |
| [Reveal Ball](real_world/reveal_ball) | memory, human-in-the-loop | [486 lines](real_world/reveal_ball/policy/policy.py) |
| [Digit Drawing](real_world/digit_drawing) | memory, human-in-the-loop, tool use | [176 lines](real_world/digit_drawing/policy/policy.py) |
| [Repeated Toy Placement](real_world/repeated_toy_placement) | deformable objects, long-horizon, memory, human-in-the-loop | [621 lines](real_world/repeated_toy_placement/policy/policy.py) |

</details>

Runtime code counts the nonblank lines of the Python files in each `policy/` folder. Each task folder has a README with a video,
the task, the cameras used, the execution settings and a guide to the files. Success rates are reported in the paper. More in [`real_world/`](real_world).

### Adapting a finished program

The agent can edit a finished program for a new situation instead of writing a new one.

<table>
  <tr>
    <td width="50%" valign="top"><img src="assets/adapt_reveal.gif" alt="Reveal Ball under a moving light"><br><b>Moving light</b> · one new demonstration in the dark</td>
    <td width="50%" valign="top"><img src="assets/adapt_insert.gif" alt="Small-pin Insertion under a moving light"><br><b>Moving flashlight</b> · one new demonstration in the dark</td>
  </tr>
  <tr>
    <td width="50%" valign="top"><img src="assets/adapt_towel.gif" alt="Towel Folding with new towel colours"><br><b>New towel colours</b> · one new demonstration</td>
    <td width="50%" valign="top"><img src="assets/adapt_letters.gif" alt="Digit Drawing extended to letters"><br><b>Letters instead of digits</b> · a text instruction only</td>
  </tr>
</table>

The four adapted programs are in [`real_world/adaptation/`](real_world/adaptation).

### RoboTwin 2.0

The tested program for each of the 50 tasks. See [`robotwin/`](robotwin).

### Simulated tasks

| Task | Simulator | What the policy sees | Runtime code |
| --- | --- | --- | :---: |
| [Ping-pong juggling](sim_tasks/ping_pong_juggling) | MuJoCo, Franka Panda with a paddle | 2 RGB cameras + paddle pose | [872 lines](sim_tasks/ping_pong_juggling/policy/policy.py) |
| [Pen spinning](sim_tasks/pen_spinning) | wuji-mjlab, Wuji Hand 2 | 2 RGB cameras + 20 joint angles | [556 lines](sim_tasks/pen_spinning/policy/policy.py) |
| [In-hand cube rotation](sim_tasks/cube_rotation) | MuJoCo Playground, LEAP hand | 2 RGB cameras + 16 joint angles | [654 lines](sim_tasks/cube_rotation/policy/policy.py) |
| [Push-T](sim_tasks/push_t) | gym-pusht | one 96×96 RGB image + pusher position | [1122 lines](sim_tasks/push_t/policy/policy.py) |
| [Dex-S0 spray painting](sim_tasks/dex_s0_spray) | DexSuite, Sharpa hand | wrist depth + finger angles + upstream plan | [583 lines](sim_tasks/dex_s0_spray/policy/policy.py) |

None of them gets the simulator's object state. Results are on each task page; to run the policies and reproduce
them, see [`claude_exploration_setup/`](claude_exploration_setup), the simulation setup Claude explored these tasks in.

## Run a released policy

```bash
# Load one policy and run a few decisions on synthetic inputs
uv run scripts/run_policy.py real_world/small_pin_insertion/policy

# Check every policy in this repository
uv run scripts/check_policies.py
```

A control loop on your robot looks like this (`robot.observe` and `robot.send` stand for your own robot interface):

```python
import sys
sys.path.insert(0, "scripts")
import pcp_runtime as rt

policy, manifest = rt.load_bundle("real_world/small_pin_insertion/policy")
policy.reset()
issued, first = 0, True
while True:
    head, views, state = robot.observe()    # uint8 RGB images, measured RAW16 state
    observation = rt.make_observation(manifest, head, state, views=views,
                                      first=first, action_index=issued)
    chunk = rt.check_actions(policy.predict(observation, horizon=16), manifest=manifest)
    first = False
    if rt.debug_state(policy).get("terminal"):
        break                               # a terminal decision issues no action
    for action in chunk[:4]:                # 4 = actions executed per chunk for this task
        robot.send(action)                  # absolute end-effector targets at 15 Hz
        policy.on_action_issued(action)     # only for commands that were actually sent
        issued += 1
```

Load one policy per Python process; policies bring their own helper modules.

## Repository layout

```text
prompt/
  pixel_code_policy_prompt.md   the one task-agnostic prompt
  technical_interface.md        the data and policy interface given with the prompt
pixel_policy/                   demonstration reader and observation type used by the agent
scripts/
  convert_h1_2_to_zarr.py       convert H1-2 LeRobot right arm and hand demonstrations
  verify_h1_2_fk.py              check H1-2 positions and orientations against Pinocchio
  convert_rmb_to_zarr.py         convert RoboManipBaselines demonstrations to Zarr
  make_task_prompt.py           fill in the prompt for one run
  pcp_runtime.py                load a policy, build observations, check actions
  run_policy.py                 run one policy on recorded or synthetic inputs
  check_policies.py             check every policy in this repository
real_world/<task>/              README + policy/ (run-time files) for 14 real-world tasks
real_world/adaptation/<case>/   four adapted programs
robotwin/<task>/                README + policy/ for each of the 50 RoboTwin 2.0 tasks
sim_tasks/<task>/               README + policy/ for five simulated tasks (juggling, pen, cube, Push-T, Dex-S0)
claude_exploration_setup/       the simulation setup Claude explored the simulated tasks in: run and reproduce them
assets/                         videos used in the READMEs
```

## Citation

```bibtex
@article{jiang2026pixelcode,
  title   = {Pixel Code Policy: Discovering Simple Visuomotor Programs from Demonstrations},
  author  = {Jiang, Hanxiao and Hong, Chenhao and Yu, Qinxi and
             Gong, Yuwen and Wang, Shenlong and Li, Yunzhu},
  journal = {arXiv preprint arXiv:2611.40331},
  year    = {2026}
}
```

## License

This repository is released under the [MIT License](LICENSE).
