# CAPS-PPO

**Condition-aware PPO with Predictive Screening** for freight train control under operating constraints and temporary speed restrictions (TSRs).

[中文说明](README_zh.md) · [Environment interface](docs/interface.md) · [Model card](docs/model_card.md)

This repository provides the policy networks, a portable behavioral cloning (BC) and PPO training core, trained tensor-only weights, training commands, and an architecture diagram. The policy selects notch commands using normalized train and route observations and an externally computed feasible-action mask.

**The railway data are confidential and are not distributed.** Route geometry, station identities and coordinates, timetables, event locations, demonstration trajectories, experiment records, and the private simulator are excluded. The numerical smoke test below checks software execution only; it is not a train simulation or evidence of control performance. Reproducing the paper's private-route results requires the withheld environment and data.

## Problem setting and framework

![Figure 1: train control setting](docs/Figure_1.jpg)

**Figure 1.** A local TSR is announced during a journey. Station labels, gradient strips, speed curves and notch curves are schematic; vehicle photographs are illustrative. This figure does not disclose the experimental railway geometry.

![Figure 2: CAPS-PPO control framework](docs/Figure_2.jpg)

**Figure 2.** Offline policy training and online constrained control. The normalized observation feeds the MLP, while predictive screening supplies the feasible-action mask. The MLP drawing describes an individual actor; the checkpoint's branch routing is specified in the model card.

![CAPS-PPO training architecture](docs/architecture.jpg)

The figure is a conceptual overview. The exported checkpoint additionally retains its inherited normal-operation repair branch; the exact routing is described in the model card.

## Selected experimental result

![Figure 5: TSR comparison](docs/Figure_5.jpg)

**Figure 5.** Frozen-system comparison under TSRs with measured computation delay. Successful policy or returned-plan execution is recorded in 38/45 tasks for CAPS-PPO, 34/45 for PSO and 0/45 for DP under the tested settings. Completion without a returned plan is not counted as planner-supported success.

Energy is positive mechanical traction energy over the full journey. CAPS-PPO uses 5.64% less pooled energy than PSO on their 34 common successful tasks: 1.32% more on nine nominal tasks and 9.50% less on 25 additional-condition tasks. These groups belong to reused development comparisons, not an independent generalization test. DP has no eligible paired energy comparison.

The timing panel reports mean **cumulative computation after notification** across all 45 cases, excluding plant simulation and the shared prefix; it is not single-decision inference latency. The figure uses one recorded run per case, without repeated-run uncertainty estimates. Only this aggregate image is distributed; underlying task records and railway data remain excluded.

## Included files

| Path | Contents |
| --- | --- |
| `caps_ppo/models.py` | Checkpoint-compatible MLP actor/critic, condition residual, causal event switching and normal repair |
| `caps_ppo/training.py` | BC, masked PPO, teacher assistance and feasibility-preserving checkpoint selection |
| `caps_ppo/interfaces.py` | Contract for a user-supplied simulator, demonstrations and development evaluator |
| `caps_ppo/inference.py` | Masked action selection and action-index to notch conversion |
| `weights/caps_ppo.pt` | Trained weights: a plain PyTorch tensor dictionary |
| `weights/manifest.json` | Weight checksum and model dimensions |
| `docs/architecture.jpg` | Architecture diagram |
| `docs/Figure_1.jpg`, `docs/Figure_2.jpg` | Problem-setting and control-framework diagrams |
| `docs/Figure_5.jpg` | Aggregate TSR comparison figure |
| `tests/` | Software checks, including frozen branches and causal switching |

## Installation and quick check

Use Python 3.10 or later with PyTorch 2.6 or later. Run these commands from the repository root. CPU execution is sufficient for the checks; an appropriately installed CUDA build of PyTorch can be used for training.

```bash
python -m pip install -e .
python -m caps_ppo.cli verify --checkpoint weights/caps_ppo.pt
python -m unittest discover -s tests -v
python -m caps_ppo.cli smoke --output runs/smoke
```

Choose a fresh output directory for each run. The smoke command performs a short BC/PPO update on generated numerical observations and saves a checkpoint. Its success does not establish physical feasibility, energy savings or performance on new railway lines.

## Inference

```python
from caps_ppo.checkpoint import load_policy
from caps_ppo.inference import choose_action, action_to_notch

policy = load_policy("weights/caps_ppo.pt", device="cpu")
# Supply these from your simulator using docs/interface.md:
# observation: 114 normalized float values
# feasible_mask: 181 booleans, at least one True
action, log_probability, state_value = choose_action(
    policy, observation, feasible_mask, deterministic=True
)
notch = action_to_notch(action)  # -9.0 to +9.0 in increments of 0.1
```

The screening layer belongs to the environment adapter. It must evaluate the relevant train dynamics and constraints. An all-allowed mask is not a replacement for predictive screening. The public core raises an error for an empty mask; the simulator must explicitly terminate or handle an infeasible state instead of silently selecting an unsafe command.

## Training with your own environment

Implement an importable `your_adapter:build_provider(config)` factory following [the interface specification](docs/interface.md). It supplies feasible demonstrations, training episodes and a fixed development evaluation set. Store its configuration and railway data outside the tracked release files. `caps_ppo/synthetic.py` demonstrates the API, not railway physics.

Train a normal-operation policy:

```bash
python -m caps_ppo.cli train --stage normal --adapter your_adapter:build_provider --adapter-config private/normal.json --output runs/normal --seed 9321 --threads 2 --bc-steps 1200 --ppo-updates 64
```

Initialize an event policy from that normal policy, then train only on notified-event states:

```bash
python -m caps_ppo.cli train --stage event --checkpoint runs/normal/selected.pt --adapter your_adapter:build_provider --adapter-config private/event.json --output runs/event --seed 9321 --threads 2 --bc-steps 1200 --ppo-updates 64
```

Alternatively, refine the event branch of the supplied trained checkpoint:

```bash
python -m caps_ppo.cli train --stage event --checkpoint weights/caps_ppo.pt --adapter your_adapter:build_provider --adapter-config private/event.json --output runs/event_refinement --seed 9321 --threads 2 --bc-steps 1200 --ppo-updates 64
```

Add `--device cuda` to use a compatible GPU. This does not automatically parallelize the simulator. For independent training seeds, repeat the full procedure with distinct seeds and directories; never select checkpoints using the final test set.

These commands describe the portable release workflow. They do **not** regenerate the full historical training lineage of the supplied checkpoint, which includes earlier normal-policy training and repair. The release has no private teacher-search pipeline or route fixtures.

### Training settings and selection

The default refinement recipe exposes the feasibility-stage settings, not an unused later energy-refinement recipe:

| Setting | Default |
| --- | --- |
| BC steps / learning rate | 1200 / 1e-4 |
| PPO updates / learning rate | 64 / 1e-5 |
| Rollout / minibatch / epochs | 512 / 256 / 2 |
| Discount / GAE lambda / PPO clip | 1.0 / 0.995 / 0.08 |
| Entropy coefficient / gradient norm cap | 0.002 / 0.5 |
| Teacher CE coefficient | 0.2 in the final-kilometre region, 0.1 elsewhere |
| Value error coefficient | 0.25 times mean squared error, matching this training implementation |
| Step reward | 10 × progress in km − traction energy in kWh / 200 − 0.002 |
| Terminal reward | +100 on success, −100 on failure |

BC uses a mixture of the mean loss and the largest quarter of sample losses. Demonstration sampling weights come from the adapter; task priorities are increased when protected tasks fail. The rollout stores observations, actions, old log probabilities, rewards, terminal flags, values and action masks. PPO recomputes distributions using the recorded masks.

Checkpoints must preserve the identities of all previously retained feasible development tasks. Candidates are ranked lexicographically by feasible-task count, summed lateness and summed traction energy. Evaluation is adapter-defined, with zero inserted computation delay in this training selector. Real-time evaluation and independent testing must be conducted separately. The selector does not claim a formal guarantee for unseen tasks.

## Data and model scope

The exported file contains 48 tensors (852,036 parameters) and no optimizer, trajectories or checkpoint metadata. Tensor values are preserved from the trained checkpoint. Its 114-dimensional input includes five anonymous route slots; no physical mapping is distributed. The inherited route-slot repair and train-parameter gate remain part of the model, so a new route cannot be made equivalent by renaming its identifier. Adapt and validate the model on your own environment.

The repository uses an allowlist `.gitignore` to exclude local data and run artifacts by default. Check any files explicitly staged with `git add -f`. Removing raw data and metadata is not a formal guarantee against information memorized by trained weights; no differential-privacy claim is made.

## License

Code, released weights and the architecture image are provided under the [MIT License](LICENSE). Confidential railway data are not part of this release and are not licensed by this repository.
