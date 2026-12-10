"""Measure the three single-organism models: growth, persistence and regeneration.

For each model, a batch of seeds is grown for 1000 steps, recording at every step
  - the error against the target (RGBA MSE),
  - the alpha mass (how much organism there is),
  - the step change (how much the pattern moves from one step to the next),
  - viability (alive and stable, thresholds in nca/metrics.py).
In a copy of the run, the organisms are damaged at step 300 and followed for 300 more
steps, to see whether (and how fast) they regrow.

Outputs:
    figures/baseline_persistence.png   MSE vs step
    figures/baseline_regeneration.png  MSE vs steps after the damage
    figures/baseline_mass.png          alpha mass vs step
    figures/baseline_change.png        step change vs step
    figures/baseline_viability.png     fraction of viable organisms vs step
    results/baseline.json              the key numbers

Run from the repository root (evaluation runs on the CPU, ~1 minute):
    uv run python experiments/eval_baseline.py
"""

import argparse
import json
from pathlib import Path

import torch

from nca.data import load_target
from nca.metrics import MAX_CHANGE, alpha_mass, is_viable, rgba_mse, step_change
from nca.model import make_seed, rollout
from nca.pool import damage
from nca.train import load_run
from nca.viz import plot_curves

STEPS = 1000        # length of the persistence run
DAMAGE_AT = 300     # step at which the organisms are damaged
AFTER = 300         # steps followed after the damage
RECOVERED = 0.1     # "recovered" = less than 10% of the extra error caused by the damage is left


def measure(model, x: torch.Tensor, steps: int, target: torch.Tensor, chunk: int = 50):
    """Run the NCA for `steps` steps from x, measuring every step.

    Returns (final state, {"mse", "mass", "change", "viable"}), each a tensor
    [steps + 1, n] (at step 0 change is 0 and viable is False). The rollout is done in chunks of `chunk` steps so that
    only a few states are kept in memory at a time.
    """
    ref_mass = alpha_mass(target[None]).item()  # target[None]: [1, 4, H, W], alpha is channel 3
    mse, mass, change = [rgba_mse(x, target)], [alpha_mass(x)], [torch.zeros(x.shape[0])]
    viable = [torch.zeros(x.shape[0], dtype=torch.bool)]
    done = 0
    while done < steps:
        states = rollout(model, x, min(chunk, steps - done))
        for prev, cur in zip(states[:-1], states[1:]):
            mse.append(rgba_mse(cur, target))
            mass.append(alpha_mass(cur))
            change.append(step_change(cur, prev))
            viable.append(is_viable(cur, prev, ref_mass))
        x = states[-1]
        done += len(states) - 1
    return x, {"mse": torch.stack(mse), "mass": torch.stack(mass), "change": torch.stack(change),
               "viable": torch.stack(viable)}


def recovery_step(mse: torch.Tensor) -> list[int | None]:
    """Steps after the damage until each sample is back near its pre-damage error.

    mse: [AFTER + 2, n], where row 0 is the error just *before* the damage and row 1
    just after it. Returns one value per sample, None if it never recovers.
    """
    before, after = mse[0], mse[1]
    threshold = before + RECOVERED * (after - before)
    result = []
    for i in range(mse.shape[1]):
        ok = (mse[1:, i] <= threshold[i]).nonzero()
        result.append(int(ok[0]) if len(ok) else None)
    return result


parser = argparse.ArgumentParser()
parser.add_argument("--runs", nargs="+",
                    default=["checkpoints/growing", "checkpoints/persistent", "checkpoints/regenerating"])
parser.add_argument("--n", type=int, default=8, help="organisms per model")
args = parser.parse_args()

curves = {"mse": {}, "mass": {}, "change": {}, "viable": {}, "regen": {}}
results = {}
for run in args.runs:
    name = Path(run).name
    model, cfg = load_run(run)
    target = load_target(cfg.targets[0])
    torch.manual_seed(0)  # same coin flips for every model

    # Persistence: 0 -> DAMAGE_AT -> STEPS, keeping the state at DAMAGE_AT.
    x300, first = measure(model, make_seed(args.n), DAMAGE_AT, target)
    _, rest = measure(model, x300, STEPS - DAMAGE_AT, target)
    m = {k: torch.cat([first[k], rest[k][1:]]) for k in first}  # [STEPS + 1, n]

    # Regeneration: damage the step-300 organisms (same wounds for every model) and follow them.
    hurt = damage(x300, generator=torch.Generator().manual_seed(1))
    _, regen = measure(model, hurt, AFTER, target)
    regen_mse = torch.cat([m["mse"][DAMAGE_AT:DAMAGE_AT + 1], regen["mse"]])  # row 0 = before damage
    rec = recovery_step(regen_mse)

    for k in ("mse", "mass", "change", "viable"):
        curves[k][name] = m[k].float().mean(dim=1).tolist()
    curves["regen"][name] = regen_mse.mean(dim=1).tolist()

    recovered = [r for r in rec if r is not None]
    results[name] = {
        "mse_at": {t: m["mse"][t].mean().item() for t in (96, 300, 1000)},
        "mass_at_1000": m["mass"][STEPS].tolist(),
        "change_at_1000": m["change"][STEPS].tolist(),
        "viable_at_1000": f"{int(m['viable'][STEPS].sum())}/{args.n}",
        "regeneration": {
            "mse_before": regen_mse[0].mean().item(),
            "mse_after_damage": regen_mse[1].mean().item(),
            "mse_300_after": regen_mse[-1].mean().item(),
            "recovered": f"{len(recovered)}/{len(rec)}",
            "recovery_steps": rec,
            "viable_300_after": f"{int(regen['viable'][AFTER].sum())}/{args.n}",
        },
    }
    r = results[name]
    print(f"\n{name}")
    print("  MSE at steps 96 / 300 / 1000: " + " / ".join(f"{v:.5f}" for v in r["mse_at"].values()))
    print(f"  alpha mass at 1000:  min {min(r['mass_at_1000']):.0f}  max {max(r['mass_at_1000']):.0f}")
    print(f"  step change at 1000: min {min(r['change_at_1000']):.5f}  max {max(r['change_at_1000']):.5f}")
    print(f"  viable at 1000: {r['viable_at_1000']}")
    g = r["regeneration"]
    print(f"  damage at 300: MSE {g['mse_before']:.5f} -> {g['mse_after_damage']:.5f} "
          f"-> {g['mse_300_after']:.5f} after {AFTER} steps; recovered {g['recovered']}, steps {rec}; "
          f"viable {g['viable_300_after']}")

target_mass = alpha_mass(load_target("lizard")[None]).item()
empty_mse = (load_target("lizard") ** 2).mean().item()
plot_curves(curves["mse"], Path("figures/baseline_persistence.png"), ylabel="RGBA MSE",
            xlabel="NCA step", hlines={"empty grid": empty_mse})
plot_curves(curves["regen"], Path("figures/baseline_regeneration.png"), ylabel="RGBA MSE",
            xlabel=f"NCA steps after the damage (0 = just before, damage at step {DAMAGE_AT})",
            hlines={"empty grid": empty_mse})
plot_curves(curves["mass"], Path("figures/baseline_mass.png"), ylabel="alpha mass", log=False,
            xlabel="NCA step", hlines={"target": target_mass})
plot_curves({k: v[1:] for k, v in curves["change"].items()}, Path("figures/baseline_change.png"),
            ylabel="step change (mean |ΔRGBA|)", xlabel="NCA step", hlines={"viability limit": MAX_CHANGE})
plot_curves(curves["viable"], Path("figures/baseline_viability.png"), ylabel="fraction viable", log=False,
            xlabel="NCA step")

Path("results").mkdir(exist_ok=True)
Path("results/baseline.json").write_text(json.dumps(results, indent=2))
print(f"\ntarget alpha mass {target_mass:.0f}; figures in figures/, numbers in results/baseline.json")
