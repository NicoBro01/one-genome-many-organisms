"""Hybrids: what grows from a genome halfway between two organisms?

Takes the genomes of two organisms, a and b, and mixes them on a straight line,
    g(t) = (1 - t) * g_a + t * g_b,
then grows a seed with each mixed genome. The model was trained only on the genomes
at t = 0 and t = 1: everything in between is new to it.

Outputs ({name} is the name of the run folder):
    figures/{name}_hybrid_{a}_{b}.png    one organism per value of t, from a to b
    results/{name}_hybrid_{a}_{b}.json   distance to both parents, mass and viability

Run from the repository root (on the CPU, under a minute):
    uv run python experiments/hybrids.py --run runs/g3_global --pair lizard butterfly
"""

import argparse
import json
from pathlib import Path

import torch

from nca.data import load_targets
from nca.evaluate import interpolate, measure
from nca.metrics import alpha_mass, nearest_target, rgba_mse
from nca.model import broadcast_genome, make_seed
from nca.train import load_run
from nca.viz import save_grid, to_rgb

parser = argparse.ArgumentParser()
parser.add_argument("--run", default="runs/g3_global")
parser.add_argument("--pair", nargs=2, default=["lizard", "butterfly"], metavar=("A", "B"))
parser.add_argument("--steps-t", type=int, default=9, help="number of values of t from 0 to 1")
parser.add_argument("--steps", type=int, default=500, help="NCA steps")
parser.add_argument("--n", type=int, default=4, help="seeds per value of t")
args = parser.parse_args()

name = Path(args.run).name
model, cfg = load_run(args.run)
names = list(cfg.targets)
for organism in args.pair:
    if organism not in names:
        parser.error(f"{organism!r} is not in this model: choose from {names}")
a, b = (names.index(organism) for organism in args.pair)
targets = load_targets(names)

ts = torch.linspace(0, 1, args.steps_t)
t = ts.repeat_interleave(args.n)  # n seeds for each value of t
with torch.no_grad():
    genomes = interpolate(model.genomes.weight[a], model.genomes.weight[b], t)
    g = broadcast_genome(genomes, targets.shape[-1])

# A hybrid has no target, so the mass expected from a healthy one is the same mix of
# its parents' masses.
mass_a, mass_b = alpha_mass(targets[a:a + 1]), alpha_mass(targets[b:b + 1])
torch.manual_seed(0)
x, m = measure(model, make_seed(len(t)), args.steps, targets[a], ref_mass=(1 - t) * mass_a + t * mass_b, g=g)

to_a, to_b = rgba_mse(x, targets[a]), rgba_mse(x, targets[b])
nearest = nearest_target(x, targets)
results = []
print(f"    t   to {args.pair[0]:<10} to {args.pair[1]:<10}  mass  change   viable  nearest target")
for i, value in enumerate(ts.tolist()):
    s = slice(i * args.n, (i + 1) * args.n)
    near = [names[k] for k in nearest[s].tolist()]
    r = {"t": value, "mse_a": to_a[s].mean().item(), "mse_b": to_b[s].mean().item(),
         "mass": m["mass"][-1][s].mean().item(), "change": m["change"][-1][s].mean().item(),
         "viable": m["viable"][-1][s].sum().item(), "n": args.n, "nearest": near}
    results.append(r)
    print(f"{value:5.3f}   {r['mse_a']:.5f}       {r['mse_b']:.5f}      {r['mass']:5.0f}  {r['change']:.1e}"
          f"   {r['viable']}/{args.n}    {', '.join(sorted(set(near)))}")

stem = f"{name}_hybrid_{args.pair[0]}_{args.pair[1]}"
save_grid(to_rgb(x[::args.n]), Path(f"figures/{stem}.png"), nrow=args.steps_t, scale=2)
Path("results").mkdir(exist_ok=True)
Path(f"results/{stem}.json").write_text(json.dumps(results, indent=2))
print(f"Saved figures/{stem}.png and results/{stem}.json")
