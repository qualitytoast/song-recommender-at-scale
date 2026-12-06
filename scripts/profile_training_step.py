"""Where does a training step's time go? Measures the phases of the retriever's
training step for a config, to decide which speed-ups are worth making.

    python scripts/profile_training_step.py --config configs/p3_50k.toml
    python scripts/profile_training_step.py --config ... --device cpu --seconds 60 --speed-only

Two measurements:
  1. Real speed: steps run exactly as in training (no waiting between phases), averaged.
  2. Breakdown: the same step with the GPU forced to finish after each phase
     (torch.mps.synchronize), so each phase can be timed on its own. Forcing
     those waits stops the CPU and GPU from overlapping work, so the phases add
     up to a bit more than the real step; the shares are what matter.
Also splits the optimizer step between the big per-ID tables (song, artist,
album, genre, name-word vectors and output rows) and the small shared layers.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from recsys.config import load_config  # noqa: E402
from recsys.data import build_dataset  # noqa: E402
from recsys.lazy_adam import LazyAdamW, chunk_rows  # noqa: E402
from recsys.model import build_model  # noqa: E402
from recsys.sampled import (candidate_set, draw_random_songs, log_q, random_probs,  # noqa: E402
                            sampled_softmax_loss)
from recsys.train import make_optimizer, pick_device  # noqa: E402


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()


def per_id_table(name, param, vocab_size):
    """True for the big tables with one row per song/artist/album/genre/word."""
    return param.dim() >= 1 and param.shape[0] > 1000 and ("embedding" in name or "features" in name
                                                           or "genres" in name or "name_words" in name
                                                           or name.startswith("output"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch-size", type=int, help="chunks per step instead of the config's")
    ap.add_argument("--autocast", choices=["bf16", "fp16"], help="run forward and loss in 16-bit (mixed precision)")
    ap.add_argument("--freeze-tables", action="store_true",
                    help="no gradients or updates for the per-ID tables: the most row-only updates could save")
    ap.add_argument("--negatives", type=int, help="random songs per batch (sampled_negatives) instead of the config's")
    ap.add_argument("--compile", action="store_true",
                    help="torch.compile the forward pass and loss (fuses small GPU operations)")
    ap.add_argument("--device", choices=["mps", "cpu"], help="where to train (default: the GPU if there is one)")
    ap.add_argument("--seconds", type=float, help="time steps for this long instead of --steps (runs side by side)")
    ap.add_argument("--speed-only", action="store_true", help="only the real speed, not the breakdown")
    args = ap.parse_args()

    cfg = load_config(args.config)
    t = cfg.train
    assert t.objective == "every_position" and t.softmax == "sampled", "profiles the p3 training setup"
    assert t.target_songs == 1, "profiles training on the next song (train.py's target_songs > 1 step isn't here)"
    ds = build_dataset(cfg)
    device = torch.device(args.device) if args.device else pick_device()
    torch.manual_seed(1)
    model = build_model(cfg, ds).to(device)
    lazy = t.optimizer == "lazy_adamw"
    if args.freeze_tables:
        for n, p in model.named_parameters():
            if per_id_table(n, p, len(ds.vocab)):
                p.requires_grad_(False)
    optimizer = LazyAdamW(model, t.lr, t.weight_decay) if lazy else make_optimizer(model.parameters(), t)
    song_features = {name: ds.song_features[name][0] for name in model.feature_names}
    X, Y, N = (torch.from_numpy(a).to(device) for a in (ds.chunks.inputs, ds.chunks.targets, ds.chunks.names))
    V, B = len(ds.vocab), args.batch_size or t.batch_size
    n_random = args.negatives or t.sampled_negatives
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(args.autocast)
    autocast = lambda: torch.autocast(device.type, dtype=dtype, enabled=dtype is not None)
    counts = torch.bincount(Y[Y != -100], minlength=V).float()
    target_freq = counts / counts.sum()
    probs = random_probs(target_freq, t.negative_power)
    draw = None if t.negative_power == 0 else probs.cpu()
    gen = torch.Generator().manual_seed(0)
    order_cpu = torch.randperm(len(X), generator=torch.Generator().manual_seed(1))
    order = order_cpu.to(device)

    table_params = [p for n, p in model.named_parameters() if per_id_table(n, p, V)]
    shared_params = [p for n, p in model.named_parameters() if not per_id_table(n, p, V)]
    n_table, n_shared = sum(p.numel() for p in table_params), sum(p.numel() for p in shared_params)
    print(f"{args.config}: {V:,} songs | {sum(p.numel() for p in model.parameters()):,} params: "
          f"{n_table:,} in per-ID tables, {n_shared:,} in shared layers | batch {B} chunks"
          f" | {n_random:,} negatives{' | compiled' if args.compile else ''}"
          f"{' | autocast ' + args.autocast if args.autocast else ''}{' | tables frozen' if args.freeze_tables else ''}")

    def forward_loss(xb, nb, yb, candidates, real, correction):
        logits = model(xb, nb, all_positions=True, candidates=candidates)
        return sampled_softmax_loss(logits.float(), yb, candidates, real, correction)
    if args.compile:
        forward_loss = torch.compile(forward_loss)

    def step(i, timings=None):
        mark = lambda name: None
        if timings is not None:
            clock = [time.perf_counter()]

            def mark(name):
                sync(device)
                now = time.perf_counter()
                timings[name] = timings.get(name, 0.0) + now - clock[0]
                clock[0] = now
        model.train()
        start_row = (i * B) % len(X)
        idx = order[start_row:start_row + B]
        xb, yb, nb = X[idx], Y[idx], N[idx]
        random_songs = draw_random_songs(n_random, V, gen, draw)
        candidates, real = candidate_set(yb, random_songs)
        correction = log_q(candidates, (yb != -100).sum(), target_freq, n_random, probs)
        mark("batch + candidate sampling")
        with autocast():
            if args.compile:  # forward and loss are one compiled piece, so they're timed together
                loss = forward_loss(xb, nb, yb, candidates, real, correction)
                mark("forward + loss (compiled)")
            else:
                logits = model(xb, nb, all_positions=True, candidates=candidates)
                mark("forward")
                loss = sampled_softmax_loss(logits.float(), yb, candidates, real, correction)
                mark("loss")
        optimizer.zero_grad()
        loss.backward()
        mark("backward")
        if lazy:
            idx_cpu = order_cpu[start_row:start_row + B].numpy()
            Y_cpu = ds.chunks.targets[idx_cpu]
            optimizer.step(chunk_rows(ds.chunks.inputs[idx_cpu], Y_cpu, Y_cpu, random_songs.numpy(), ds.chunks.names[idx_cpu],
                                      song_features, ds.song_genres if model.input_genres is not None else None,
                                      device))
        else:
            optimizer.step()
        mark(f"optimizer step ({t.optimizer})")
        return loss

    for i in range(20):  # warm up
        step(i)
    sync(device)
    start = time.perf_counter()
    n = 0
    while (time.perf_counter() - start < args.seconds) if args.seconds else n < args.steps:
        loss = step(n)
        n += 1
    loss.item()
    real_ms = (time.perf_counter() - start) / n * 1000
    steps_per_epoch = -(-len(X) // B)
    print(f"\n1. real speed on {device.type} ({n:,} steps from {time.strftime('%H:%M:%S', time.localtime(start))}): "
          f"{real_ms:.1f} ms per step x {steps_per_epoch:,} steps = {real_ms * steps_per_epoch / 60000:.1f} min per epoch",
          flush=True)
    if args.speed_only:
        return

    timings = {}
    for i in range(args.steps):
        step(i, timings)
    total = sum(timings.values())
    print(f"\n2. breakdown (GPU forced to finish after each phase; {total / args.steps * 1000:.1f} ms per step):")
    for name, seconds in timings.items():
        print(f"   {name:28}{seconds / args.steps * 1000:7.1f} ms  {seconds / total:6.1%}")

    # Regular AdamW's cost split by parameter group, for reference (timed separately).
    for label, params in [("per-ID tables", table_params), ("shared layers", shared_params)]:
        opt = torch.optim.AdamW(params, lr=t.lr, weight_decay=t.weight_decay)
        for p in params:
            p.grad = torch.zeros_like(p)
        for _ in range(10):
            opt.step()
        sync(device)
        s = time.perf_counter()
        for _ in range(args.steps):
            opt.step()
        sync(device)
        print(f"   AdamW on {label:14} {(time.perf_counter() - s) / args.steps * 1000:7.1f} ms  "
              f"({sum(p.numel() for p in params):,} params)")
    rows = [len(torch.unique(torch.cat([Y[order[i * B:(i + 1) * B]].flatten(), X[order[i * B:(i + 1) * B]].flatten()])))
            for i in range(50)]
    print(f"\nsongs a batch actually uses (context + targets, before random negatives): median {int(np.median(rows)):,} "
          f"of {V:,} ({np.median(rows) / V:.2%}); with {n_random:,} random negatives at most "
          f"~{int(np.median(rows)) + n_random:,} ({(np.median(rows) + n_random) / V:.1%})")


if __name__ == "__main__":
    main()
