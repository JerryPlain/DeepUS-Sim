#!/usr/bin/env python
"""Train a CUT renderer on the calibrated pairs (GPU, about two and a half hours on an A40).

    python scripts/train_renderer.py --out runs/cut                                       # paired (default)
    python scripts/train_renderer.py --lambda-pair 0 --out runs/cut_unpaired              # plain CUT
    python scripts/train_renderer.py --pairs data/pairs/physics --out runs/physics_refined
    python scripts/train_renderer.py --pairs data/pairs/superseded --out runs/cut_superseded

Losses: LSGAN + PatchNCE (+ identity PatchNCE) + ``--lambda-pair`` x L1 to the paired real frame, both blurred.
With ``--lambda-pair 0`` the real pictures of a batch are drawn at random from the pool (genuinely unpaired).

Whole sweeps are held out (``--hold-out``; by default the test sweeps of the segmentation benchmark): the
generator never sees them, and ``log.csv`` records how well its pictures follow their anatomy
(:mod:`deepussim.eval.anatomy`). They are only watched, they choose nothing.

``<out>/generator.pt`` holds the running average of the generator's weights at the end of the schedule. Do not stop much
earlier: while the learning rate is high, the paired generator now and then falls back to bare edges for a while.
"""
from __future__ import annotations

import argparse
import copy
import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from _common import PAIRS, RUNS, TEST_SEQUENCES
from deepussim.calib import load_default_fan
from deepussim.eval.anatomy import anatomy_by_sweep
from deepussim.render.cut import CUTModel, paired_l1
from deepussim.render.neural import from_unit, to_unit


class PairDataset(Dataset):
    """``src`` = renderer input, ``tgt`` = its real US (or a random one if unpaired)."""

    def __init__(self, pairs: Path, at: np.ndarray, paired: bool = True):
        self.source = np.load(pairs / "source.npy", mmap_mode="r")
        self.us = np.load(pairs / "us.npy", mmap_mode="r")
        self.at, self.paired = at, paired

    def __len__(self) -> int:
        return len(self.at)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        j = i if self.paired else int(torch.randint(len(self.at), ()))
        return tuple(torch.from_numpy(to_unit(np.array(x[self.at[k]])))[None] for x, k in ((self.source, i), (self.us, j)))


def look(path: Path, rows: list[np.ndarray]) -> None:
    """A contact sheet at a third of the size: every row is source | generated | real."""
    from PIL import Image

    page = np.vstack(rows)
    Image.fromarray((page * 255).astype(np.uint8)).resize((page.shape[1] // 3, page.shape[0] // 3), Image.LANCZOS).save(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=Path, default=PAIRS / "cbct")
    ap.add_argument("--hold-out", nargs="*", default=list(TEST_SEQUENCES), metavar="SCAN")
    ap.add_argument("--out", type=Path, default=RUNS / "cut")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4, help="constant for 60 %% of the steps, then linear to zero")
    ap.add_argument("--ngf", type=int, default=64)
    ap.add_argument("--ndf", type=int, default=64)
    ap.add_argument("--n-blocks", type=int, default=9)
    ap.add_argument("--num-patches", type=int, default=256)
    ap.add_argument("--lambda-nce", type=float, default=1.0)
    ap.add_argument("--lambda-pair", type=float, default=10.0, help="paired L1; 0 = unpaired CUT")
    ap.add_argument("--pair-blur", type=int, default=17, help="odd window (px) of the blur before the paired L1")
    ap.add_argument("--ema", type=float, default=0.999, help="running average of the generator's weights")
    ap.add_argument("--test-every", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    args.out.mkdir(parents=True, exist_ok=True)
    sweep = np.load(args.pairs / "index.npz")["sweep"]
    held = np.isin(sweep, args.hold_out)
    paired, support = args.lambda_pair > 0, load_default_fan().support_mask()
    ds, test = PairDataset(args.pairs, np.flatnonzero(~held), paired), PairDataset(args.pairs, np.flatnonzero(held))
    dl = DataLoader(ds, args.batch, shuffle=True, num_workers=args.workers, drop_last=True, pin_memory=args.device == "cuda",
                    persistent_workers=args.workers > 0)
    print(f"{len(ds)} pairs to train on ({'paired' if paired else 'unpaired'}), {len(test)} held out: {args.hold_out}")

    form = torch.channels_last
    model = CUTModel(ngf=args.ngf, ndf=args.ndf, n_blocks=args.n_blocks, lambda_nce=args.lambda_nce,
                     num_patches=args.num_patches).to(args.device, memory_format=form)
    model.materialize(ds[0][0][None].to(args.device))
    average = copy.deepcopy(model.G).eval().requires_grad_(False)
    opt_g = torch.optim.Adam(list(model.G.parameters()) + list(model.F.parameters()), lr=args.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(model.D.parameters(), lr=args.lr, betas=(0.5, 0.999))

    def fall(step):
        return 1.0 if step < 0.6 * args.steps else max(0.02, (args.steps - step) / (0.4 * args.steps))

    plans = [torch.optim.lr_scheduler.LambdaLR(o, fall) for o in (opt_g, opt_d)]
    half = torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == "cuda")

    def some(at: np.ndarray, n: int) -> np.ndarray:
        """``n`` pairs of every sweep, in order."""
        return np.concatenate([(own := at[sweep[at] == s])[np.linspace(0, len(own) - 1, n).astype(int)]
                               for s in dict.fromkeys(sweep[at].tolist())]) if len(at) else at

    watched = some(test.at, 18)

    @torch.no_grad()
    def test_now(step: int) -> dict[str, float]:
        """Save the generator; how well do its pictures of the held-out sweeps follow the anatomy, sweep by sweep?"""
        torch.save({"G": {k: v.contiguous() for k, v in average.state_dict().items()}, "step": step,
                    "args": {k: str(v) if isinstance(v, (Path, list)) else v for k, v in vars(args).items()}},
                   args.out / "generator.pt")
        if len(watched) == 0:
            return {}
        source, real = (np.stack([x[i] for i in watched]) for x in (test.source, test.us))
        made = []
        for cut in source:
            with half:
                y = average(torch.from_numpy(to_unit(cut))[None, None].to(args.device, memory_format=form))
            made.append(from_unit(y.float().cpu().numpy()[0, 0]) * support)
        look(args.out / f"look_{step:05d}.jpg",
             [np.hstack([source[k] / 255.0, made[k], real[k] / 255.0]) for k in range(9, len(watched), 18)])
        found = anatomy_by_sweep(np.stack(made), real / 255.0, sweep[watched], support)
        return {s: round(v[0], 3) for s, v in found.items()}

    step, t0, sums, log = 0, time.time(), {}, []
    while step < args.steps:
        for src, tgt in dl:
            src, tgt = (x.to(args.device, non_blocking=True, memory_format=form) for x in (src, tgt))
            opt_g.zero_grad(set_to_none=True)
            model.D.requires_grad_(False)
            with half:
                loss, fake, parts = model.g_loss(src, tgt)
                if paired:
                    pair = paired_l1(fake, tgt, args.pair_blur)
                    loss = loss + args.lambda_pair * pair
                    parts["pair_l1"] = float(pair.detach())
            loss.backward()
            opt_g.step()
            model.D.requires_grad_(True)
            opt_d.zero_grad(set_to_none=True)
            with half:
                d = model.d_loss(tgt, fake)
            d.backward()
            opt_d.step()
            for plan in plans:
                plan.step()
            step += 1
            keep = min(args.ema, step / (step + 20))
            with torch.no_grad():
                for a, b in zip(average.parameters(), model.G.parameters()):
                    a.lerp_(b, 1 - keep)
            parts["d"] = float(d.detach())
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v
            if step % args.test_every == 0 or step == args.steps:
                n = (step - 1) % args.test_every + 1
                row = {"step": step, **{k: round(v / n, 4) for k, v in sums.items()}, **test_now(step)}
                log.append(row)
                sums = {}
                with (args.out / "log.csv").open("w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(row))
                    w.writeheader()
                    w.writerows(log)
                print(row, f"{(time.time() - t0) / step:.2f} s a step", flush=True)
            if step >= args.steps:
                break
    print(f"done -> {args.out / 'generator.pt'}")


if __name__ == "__main__":
    main()
