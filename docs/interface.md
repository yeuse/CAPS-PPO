# Simulator adapter contract

Implement `build_provider(config)` in an importable module and pass `--adapter module:build_provider`. The JSON configuration is user supplied and may refer to private files. The release contains no railway loader or private data. See the type contracts in `caps_ppo/interfaces.py` and the numerical API example in `caps_ppo/synthetic.py`.

## Observations

Return a finite NumPy float array of shape `(114,)`. The following definitions preserve checkpoint compatibility. All indexes below are zero-based; slices exclude their upper bound. Use km/h for speed, km for position, metres for train length, tonnes for mass, kN for force and seconds for time. `clip(x,a,b)` denotes clipping; `D` is section distance and `T` is the current latest arrival time relative to episode start. Use positive, nonzero denominators.

| Index | Feature |
| --- | --- |
| 0 | clip(speed / 120, 0, 2) |
| 1 | clip(acceleration in m/s², −3, 3) |
| 2 | clip(abs(position − start) / D, 0, 2) |
| 3 | clip(abs(end − position) / D, 0, 2) |
| 4 | clip(elapsed / T, 0, 2) |
| 5 | clip((T − elapsed) / T, −1, 1) |
| 6 | current notch / 9 |
| 7 | clip(seconds since last shift / 60, 0, 2) |
| 8 | clip((mass − 3000) / 1000, −2, 2) |
| 9 | clip((length − 236) / 120, −2, 2) |
| 10 | clip(applied force / 1000, −2, 2) |
| 11 | clip(max(force, 0) × max(speed, 0) / 3.6 / 3000, 0, 2); derived traction power |
| 12 | clip(current effective speed limit / 120, 0, 2) |
| 13 | clip(body-averaged equivalent gradient in per mille / 20, −2, 2) |
| 14 | clip(distance to next neutral section in metres / 2000, 0, 2) |
| 15 | neutral-section zero-notch requirement, 0 or 1 |
| 16:100 | 21 preview locations × 4 features, described below |
| 100:105 | five anonymous route slots, one-hot encoded |
| 105:111 | six event features, described below |
| 111 | terminal stop required, 0 or 1 |
| 112 | (earliest arrival − elapsed) / T |
| 113 | (latest arrival − elapsed) / T |

Preview points are spaced at 100 m, starting at the current location and ending 2000 m ahead. Each point contributes, in order: gradient / 20 clipped to [−2,2], curve resistance / 10 clipped to [0,2], effective speed limit / 120 clipped to [0,2], and a point-neutral-section indicator. Route-end extrapolation and the physical line representation must be defined consistently in the adapter.

Event features are **all zero before notification**. After notification they are: known flag 1; (event start − position) / 10 km clipped to [−2,2]; (event end − position) / 10 km clipped to [−2,2]; event speed cap / 120; min(seconds since notification / 1200, 2); permitted lateness allowance / 300. Neither the preview nor screening may reveal an unnotified event.

The repeated remaining-time features and the length centre of 236 m are retained for tensor compatibility. The condition gate has its zero at normalized length −0.5. Do not silently alter this representation when loading the supplied weights.

## Actions and masks

Action index `a` is an integer from 0 to 180. Its notch is `(a − 90) / 10`. Index 90 is zero notch. Negative commands request electric braking; positive commands request traction.

`env.action_mask()` returns 181 booleans describing admissible commands at the current state. The private simulator owns predictive forward screening, including speed constraints, the minimum notch-holding interval, force transitions and neutral-section requirements. Preserve the existing 20 s minimum interval if applying the supplied model's operating convention. Screening can extend beyond that interval under an explicitly defined braking continuation; the network is not a replacement for this dynamics calculation.

At least one action must be allowed. A known physical failure should terminate the environment or enter an explicitly implemented handling mode; do not turn an empty mask into an arbitrary feasible command. Training stores and reuses the actual rollout masks when computing old/new action probabilities.

`env.step(action)` returns `(next_observation, ignored_reward, terminated, truncated, info)`. Required `info` fields:

- `progress_km`: distance increment for this step, not cumulative distance.
- `traction_energy_kwh`: nonnegative positive mechanical traction-energy increment, not net energy after braking credit or an efficiency-converted electricity estimate.
- `task_success`: Boolean terminal outcome based on all of your constraints.

The trainer uses a 1 s step convention when applying its per-step penalty. Both termination and truncation end the GAE episode. A truncation is treated as failure unless the adapter explicitly reports task success.

## Demonstrations and sampling

`provider.demonstrations()` returns one `Demonstration` block per task. Supply observations `(N,114)`, integer actions `(N,)`, recorded masks `(N,181)`, final-kilometre flags `(N,)`, nonnegative sample weights `(N,)` and `initial_policy_feasible`. Remove forced-action samples (only one allowed command) from BC data. The demonstrated command must be permitted by its mask. All event-stage samples must have the known flag enabled.

Sample weights are normalized within each block. The adapter is responsible for any teacher-quality weighting; no private anchor trajectories or search records are distributed. Initial task priorities are 1 for initially feasible tasks and 3 otherwise. Repeated protected-task failures increase that priority up to 24. Auxiliary teacher updates sample blocks uniformly and sample states using their supplied weights.

`provider.reset_training(rng, curriculum)` returns `(environment, initial_observation)`. In event training, reset only into notified states. If reproducing the curriculum convention, draw a verified intermediate state with probability 0.5 and a permitted notification fixture otherwise. The adapter owns all private state snapshots.

## Development evaluation

`provider.evaluate(model)` returns a fixed, nonempty list of dictionaries:

```python
{"task_id": "anonymous-task", "passed": True,
 "energy_kwh": 10.0, "lateness_s": 0.0}
```

These are schema examples, not experimental data. Keep task identities and success criteria fixed across calls. Successful rows require finite, nonnegative energy and lateness. Use deterministic masked actions and zero inserted computation delay for this training selector. Do not use the independent test set here.

Selection preserves all initially feasible and retained feasible task identities, then minimizes `(-feasible_count, sum_lateness, sum_energy)` lexicographically. This is a finite development-set rule. It neither proves future feasibility nor replaces separate timing and independent generalization experiments.
