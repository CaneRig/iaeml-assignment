"""Train, evaluate and record a PPO robotaxi policy on the three assignment maps."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np
from jax import numpy as jnp

from algorithms.evaluation import evaluate_suite, make_evaluator, record, score_results
from algorithms.navigation import init_map
from algorithms.ppo import (
    CONTROL_REPEAT, OPTIMIZER, initial_weights, load_checkpoint, make_collector, save_checkpoint,
    update,
)
from env.tasks import MAPS


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "reports" / "res" / "robotaxi_ppo.npz"
VALIDATION_PHASES = (0.0, 0.35, 1.15, 2.35)
TEST_PHASES = (0.0, -0.25, 0.25, 0.75, 1.25, 1.75, 2.25, 2.75)


def train(args: argparse.Namespace) -> None:
    """Train the shared policy and save the best validation checkpoint."""
    from tqdm import tqdm

    size = len(MAPS) * args.num_envs * args.rollout
    if size % args.minibatch:
        raise ValueError("Number of samples per update must be a multiple of --minibatch")
    maps = {map_id: init_map(map_id) for map_id in range(len(MAPS))}
    collectors = {
        map_id: make_collector(*world, args.rollout, args.num_envs)
        for map_id, world in maps.items()
    }
    evaluators = {map_id: make_evaluator(*world)[0] for map_id, world in maps.items()}
    key = jax.random.key(args.seed)
    key, init_key = jax.random.split(key)
    weights = initial_weights(init_key)
    optimizer_state = OPTIMIZER.init(weights)
    states = {}
    for map_id, (initialize, _) in collectors.items():
        key, reset_key = jax.random.split(key)
        states[map_id] = initialize(reset_key)

    best = None
    print(f"Training on {len(maps)} maps, up to {size * CONTROL_REPEAT} physics steps per update.", flush=True)
    progress = tqdm(range(1, args.updates + 1), desc="PPO training", unit="update")
    for iteration in progress:
        batches = []
        for map_id, (_, collect) in collectors.items():
            key, rollout_key = jax.random.split(key)
            states[map_id], batch = collect(weights, states[map_id], rollout_key)
            batches.append(batch)
        batch = jax.tree.map(lambda *parts: jnp.concatenate(parts, axis=0), *batches)
        key, update_key = jax.random.split(key)
        weights, optimizer_state, metrics = update(
            weights, optimizer_state, batch, update_key,
            epochs=args.epochs, minibatch_size=args.minibatch,
        )
        actor_loss, value_loss, kl = map(float, metrics)
        if not np.isfinite([actor_loss, value_loss, kl]).all():
            raise RuntimeError(f"Non-finite PPO loss at update {iteration}")
        progress.set_postfix(value_loss=f"{value_loss:.4f}", kl=f"{kl:.5f}", refresh=False)
        if iteration == 1 or iteration % args.validate_every == 0 or iteration == args.updates:
            results = evaluate_suite(maps, VALIDATION_PHASES, weights, evaluators)
            score = score_results(results)
            saved = best is None or score > best
            if saved:
                best = score
                save_checkpoint(args.checkpoint, weights, iteration, args.seed)
            tqdm.write(
                f"update {iteration:3d} | actor {actor_loss:+.4f} | value {value_loss:.4f} | "
                f"KL {kl:.5f} | success {score[1]}/{len(results)} | collisions {-score[2]} | "
                f"total steps {-score[3]}{' | saved' if saved else ''}",
            )
    print(f"Checkpoint: {args.checkpoint}", flush=True)


def evaluate(args: argparse.Namespace) -> int:
    """Evaluate the requested policy and return a failing status on missed goals."""
    ids = (args.map,) if args.map is not None else range(len(MAPS))
    maps = {map_id: init_map(map_id) for map_id in ids}
    phases = args.phases if args.phases is not None else TEST_PHASES
    results = {}
    modes = ("ppo", "reference") if args.compare else ("reference",) if args.baseline else ("ppo",)
    for mode in modes:
        baseline = mode == "reference"
        weights, metadata = (None, None) if baseline else load_checkpoint(args.checkpoint)
        methods = {map_id: make_evaluator(*world, baseline=baseline) for map_id, world in maps.items()}
        evaluations = {map_id: fn for map_id, (fn, _) in methods.items()}
        rows = evaluate_suite(maps, phases, weights, evaluations)
        results[mode] = {"checkpoint": metadata, "episodes": rows}
        print(f"{mode}: {sum(row['goal'] for row in rows)}/{len(rows)} reached the goal", flush=True)
        for row in rows:
            result = "goal" if row["goal"] else "collision" if row["collision"] else "timeout"
            print(f"  map {row['map']} | phase {row['phase']:+.2f}s | {result:9s} | {row['seconds']:.3f}s", flush=True)
        if args.video_dir is not None and (mode == "ppo" or len(modes) == 1):
            for map_id, (params, initial, _) in maps.items():
                destination = args.video_dir / f"robotaxi_{mode}_map_{map_id}.mp4"
                record(destination, weights, map_id, phases[0], params, initial, methods[map_id][1])
                print(f"  wrote {destination}", flush=True)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0 if all(row["goal"] for row in results[modes[0]]["episodes"]) else 1


def positive_int(value: str) -> int:
    """Parse a CLI argument that must be a strictly positive integer."""
    integer = int(value)
    if integer < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return integer


def show_preview(args: argparse.Namespace) -> None:
    """Open the interactive preview using the selected checkpoint and map."""
    from utils.preview import preview

    preview(args.map, args.mode, args.checkpoint)


def main() -> int | None:
    """Parse the CLI and dispatch to training, evaluation, or preview."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    training = commands.add_parser("train", help="train PPO and save the best validation checkpoint")
    training.add_argument("--updates", type=positive_int, default=48)
    training.add_argument("--rollout", type=positive_int, default=128)
    training.add_argument("--num-envs", type=positive_int, default=8)
    training.add_argument("--epochs", type=positive_int, default=10)
    training.add_argument("--minibatch", type=positive_int, default=128)
    training.add_argument("--validate-every", type=positive_int, default=4)
    training.add_argument("--seed", type=int, default=7)
    training.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    training.set_defaults(run=train)

    evaluation = commands.add_parser("evaluate", help="test a checkpoint on all maps by default")
    evaluation.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    evaluation.add_argument("--map", type=int, choices=range(len(MAPS)))
    evaluation.add_argument("--phases", type=float, nargs="+", help="traffic time offsets in seconds")
    mode = evaluation.add_mutually_exclusive_group()
    mode.add_argument("--baseline", action="store_true", help="test the reference controller alone")
    mode.add_argument("--compare", action="store_true", help="test PPO and the reference controller")
    evaluation.add_argument("--json", type=Path, help="write all metrics to JSON")
    evaluation.add_argument("--video-dir", type=Path, help="record the first phase on each map")
    evaluation.set_defaults(run=evaluate)
    viewer = commands.add_parser("preview", help="open an interactive Pygame window")
    viewer.add_argument("--map", type=int, choices=range(len(MAPS)), default=0)
    viewer.add_argument("--mode", choices=("manual", "ppo"), default="ppo")
    viewer.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    viewer.set_defaults(run=show_preview)
    args = parser.parse_args()
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
