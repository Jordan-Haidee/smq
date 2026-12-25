# Q3C implementation and benchmark

The reference is references/Q3C/paper.pdf, sections 3–4 and Algorithm 1. Under references/Q3C/code/ the comparison uses q3c/model/policies.py, q3c/model/q3c.py, q3c/utils/separation_loss_functions.py, q3c/utils/smoothing_decay_functions.py and configs/hydra_sb3_q3c_hyperparams.yaml.

## Mapping to [policies](../src/smq/q3c/policies.py) and [training](../src/smq/q3c/q3c.py)

- points implements the two-stage architecture in section 4.2. For observations [B,D] a tanh generator yields [B,N,A] normalized actions. A shared ReLU MLP scores each state-action pair, producing [B,N] per critic. The environment adapter maps [-1,1] to each physical Box interval.
- interpolate implements equations (3)–(4) with normalized score gaps, squared Euclidean distances floored at 1e-6 and an additional 1e-6 in the denominator. The top k weights select raw scores. All points are used directly when k=N. The source calls its schedule exponential but computes the square of remaining progress, which we follow.
- greedy implements equation (5) by selecting the first highest score in critic one. This exactly maximizes the discrete scores. Epsilon regularization can perturb the interpolated maximum. Tests use a 2e-5 absolute allowance for this bias on a three-point example.
- repulsion implements equation (6) using the source's reciprocal Euclidean distance averaged over distinct ordered pairs. A 1e-18 squared-distance floor avoids undefined derivatives at collisions.
- bellman and update implement equation (2) and Algorithm 1. The pseudocode mixes current and next states. As in the source, target critic one selects the next-state action, Gaussian noise is clipped to ±0.5 and the resulting action to ±1. Both target critics interpolate at that action and the smaller value bootstraps the return. Only termination masks the target. Truncation stores the final observation before reset.
- Algorithm 1 updates targets after optimization. We follow the source's environment step hook before optimization every four steps. Each critic minimizes half the sum of MSE and weighted repulsion, with independent norm clipping before Optax Adam. Targets stay fixed across gradient steps.
- JIT compiles inference and updates. vmap batches critics, lax.cond schedules Polyak averaging and lax.scan processes replay batches with leading dimension gradient_steps. Gymnasium interaction, replay sampling and logging stay on the host. TensorBoard logs episode returns and sampled loss and smoothing values.

## Pendulum-v1

Run `uv run python benchmarks/pendulum.py`. The CPU configuration uses one environment, 64×64 hidden layers and constant learning rate 0.001 in place of the reference configuration's four environments, 400×300 layers and scheduled rate. N=k=3, discount 0.98, batch size 64, warmup 1,000, replay capacity 200,000, Polyak coefficient 0.005 and separation weight 0.01.

Windows CPU, training seed 0, 50,000 transitions and 49,000 optimizer updates. Deterministic evaluation used seeds 100–109 before and after training. Mean return ± population standard deviation improved from −1234.93 ± 246.86 to −207.06 ± 76.95. Reloading reproduced the final mean. Training took 54.64 seconds (915 steps/s), including update compilation, logging and final synchronization. Evaluation warmed inference before timing. This single training seed measures a local run and cannot establish performance across seeds.

See tests/test_q3c.py for gradient, interpolation, action, episode boundary, optimizer, event and checkpoint checks.

See the [100,000-step Pendulum-v1 comparison](benchmarks.md) for results across all four agents.

## Initialization audit

SMQ now initializes the control-point generator's output bias uniformly
within ±1/√fan-in. The remaining biases stay zero. This breaks the
initial coincidence at zero observations while limiting changes to the
generator. The original benchmark above used zero biases throughout.
See the [implementation audit](mountaincar-audit.md) for the controlled
comparison and its limitations.
