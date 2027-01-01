"""Measure a multi-organism model: does each genome grow, keep and repair its organism?

Same protocol as eval_baseline.py, with all the organisms of the model at once:
1000 steps from the seed, and a copy damaged at step 300 and followed for 300 steps.

Outputs ({name} is the name of the run folder):
    figures/{name}_organisms.png   one column per organism; rows: target, steps 96, 300
                                   and 1000, just after the damage, 300 steps later
    results/{name}_eval.json       the numbers

Run from the repository root (on the CPU, ~2 minutes):
    uv run python experiments/eval_variant.py --run runs/g3_global
"""

import argparse
import json
from pathlib import Path

import torch

from nca.data import load_targets
from nca.evaluate import measure, recovery_step
from nca.metrics import nearest_target
from nca.model import broadcast_genome, make_seed
from nca.pool import damage
from nca.train import load_run
from nca.viz import save_grid, to_rgb

STEPS = (96, 300, 1000)  # steps shown and reported; the damage happens at the second one
AFTER = 300              # steps followed after the damage

parser = argparse.ArgumentParser()
parser.add_argument("--run", default="runs/g3_global")
parser.add_argument("--n", type=int, default=8, help="seeds per organism")
args = parser.parse_args()

name = Path(args.run).name
model, cfg = load_run(args.run)
names = list(cfg.targets)
targets = load_targets(names)
labels = torch.arange(len(names)).repeat_interleave(args.n)  # 0,0,...,1,1,...
own = targets[labels]                                        # each state's own target
with torch.no_grad():
    g = broadcast_genome(model.genome(labels), targets.shape[-1])

torch.manual_seed(0)
x, done, states, parts = make_seed(len(labels)), 0, {}, []
for step in STEPS:
    x, m = measure(model, x, step - done, own, g=g)
    parts.append({k: v if done == 0 else v[1:] for k, v in m.items()})  # do not count step `done` twice
    states[step], done = x, step
m = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}  # [1001, n * K]

hurt = damage(states[300], generator=torch.Generator().manual_seed(1))
healed, regen = measure(model, hurt, AFTER, own, g=g)
regen_mse = torch.cat([m["mse"][300:301], regen["mse"]])  # row 0 = just before the damage
recovery = recovery_step(regen_mse)
right = nearest_target(states[1000], targets) == labels

results = {}
print(f"{'organism':>10}  MSE@96   MSE@300  MSE@1000  correct viable change@1000  hurt     healed   recovered")
for k, organism in enumerate(names):
    mine = labels == k
    rec = [r for r, yes in zip(recovery, mine.tolist()) if yes]
    r = results[organism] = {
        "mse_at": {s: m["mse"][s][mine].mean().item() for s in STEPS},
        "correct_at_1000": right[mine].sum().item(),
        "viable_at_1000": m["viable"][1000][mine].sum().item(),
        "mass_at_1000": m["mass"][1000][mine].mean().item(),
        "max_change_at_1000": m["change"][1000][mine].max().item(),
        "mse_after_damage": regen_mse[1][mine].mean().item(),
        "mse_300_after": regen_mse[-1][mine].mean().item(),
        "recovery_steps": rec,
        "n": args.n,
    }
    print(f"{organism:>10}  " + "  ".join(f"{v:.5f}" for v in r["mse_at"].values())
          + f"   {r['correct_at_1000']}/{args.n}     {r['viable_at_1000']}/{args.n}    "
          + f"{r['max_change_at_1000']:.1e}     {r['mse_after_damage']:.5f}  {r['mse_300_after']:.5f}"
          + f"  {sum(s is not None for s in rec)}/{args.n}")

first = torch.arange(len(names)) * args.n  # the first seed of each organism
rows = [targets, *(states[s][first] for s in STEPS), hurt[first], healed[first]]
save_grid(torch.cat([to_rgb(r) for r in rows]), Path(f"figures/{name}_organisms.png"),
          nrow=len(names), scale=3)
Path("results").mkdir(exist_ok=True)
Path(f"results/{name}_eval.json").write_text(json.dumps(results, indent=2))
print(f"Saved figures/{name}_organisms.png and results/{name}_eval.json")
