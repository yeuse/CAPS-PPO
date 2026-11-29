# CAPS-PPO model card

## Artifact

`weights/caps_ppo.pt` is a plain PyTorch state dictionary, readable with `torch.load(..., weights_only=True)`. It contains 48 floating-point tensors and 852,036 parameters. The release retains all model tensors without quantization or retraining; optimizer state and all other original checkpoint fields are removed. See `weights/manifest.json` for the SHA-256 checksum.

The release provides inference and further training through a simulator adapter. No physical performance claim follows from the included synthetic software check.

## Network and branch routing

Each basic actor/critic has a 114 → 256 → 256 encoder with Tanh activations, a 181-logit actor head and a scalar value head. A condition residual policy combines a base actor with a residual actor. The gate is:

```text
g = clamp(abs(observation[8]) + abs(observation[9] + 0.5), max=1)
logits = base_logits + g * residual_logits
```

This preserves the source normalization and gate; the length normalization centre and gate zero are intentionally different.

The checkpoint contains three policy branches:

1. The inherited pre-notification branch, used when observation[105] is not greater than 0.5.
2. The event branch, used after notification.
3. The normal repair branch, overriding the first branch only when anonymous route slot 1 (observation[101]) is active and no notification is known.

The public trainer freezes the pre-notification and normal repair branches during event refinement. It optimizes the event residual network and base actor head; the base encoder stays frozen. The source architecture image is a high-level overview, not an exhaustive depiction of this checkpoint assembly.

## Intended use and limits

Use for simulation research with an environment implementing the observation and action-mask contract. The mask is supplied by a simulator; it is not predicted by the neural network. Physical screening, infeasible-state handling and evaluation remain the adapter's responsibility.

The supplied weights were trained using withheld railway environments. Their original route identifiers are represented only by anonymous slots in this release. No route mapping, station names, route geometry, teacher trajectories, event coordinates or evaluation records are included. Consequently, the public package cannot independently reproduce the private-route results or establish generalization to a new route.

The checkpoint's provenance includes earlier normal-policy training, event feasibility refinement and a normal-operation repair. The portable BC/PPO workflow exposes the feasibility-stage update and selection logic, rather than reproducing every historical training step. It does not claim that an unused energy-refinement training run produced these weights.

## Privacy and licensing

The checkpoint is restricted to named parameter tensors. Metadata stripping does not establish formal resistance to training-data inference; this model was not trained with a differential-privacy guarantee. MIT covers the released code, weights and architecture image, not the withheld railway data.
