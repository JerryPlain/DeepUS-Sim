#!/usr/bin/env python
"""Train a CUT renderer on the LC2 pairs (GPU).

    python scripts/train_renderer.py --out runs/cut_paired                    # paired (default)
    python scripts/train_renderer.py --lambda-pair 0 --out runs/cut_unpaired  # pure CUT
    python scripts/train_renderer.py --pairs data/pairs_physics/pairs.npz \\
        --out runs/cut_physics_refined                                           # physics-refined

Losses: LSGAN + PatchNCE (+ identity PatchNCE) and, if ``--lambda-pair > 0``, a *weak* L1 to
the LC2-registered real frame. With ``--lambda-pair 0`` the real US of each batch is drawn at
random from the pool (genuinely unpaired). Checkpoint: ``<out>/generator.pt`` (G, D, F, args).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from _common import PAIRS, RUNS
from deepussim.render.cut import CUTModel, paired_l1
from deepussim.render.neural import to_unit


class PairDataset(Dataset):
    """``src`` = renderer input, ``tgt`` = its registered real US (or a random one if unpaired)."""

    def __init__(self, pairs: Path, paired: bool = True, seed: int = 0):
        d = np.load(pairs, allow_pickle=True)
        self.src = d["source"] if "source" in d.files else d["cbct"]
        self.us = d["us"]
        self.paired = paired
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.src)

    def __getitem__(self, i: int) -> dict:
        j = i if self.paired else int(self.rng.integers(len(self.us)))
        return {"src": torch.from_numpy(to_unit(self.src[i]))[None],
                "tgt": torch.from_numpy(to_unit(self.us[j]))[None]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=Path, default=PAIRS)
    ap.add_argument("--out", type=Path, default=RUNS / "cut_paired")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--ngf", type=int, default=64)
    ap.add_argument("--ndf", type=int, default=64)
    ap.add_argument("--n-blocks", type=int, default=9)
    ap.add_argument("--num-patches", type=int, default=256)
    ap.add_argument("--lambda-nce", type=float, default=1.0)
    ap.add_argument("--lambda-pair", type=float, default=0.05, help="weak paired L1; 0 = unpaired CUT")
    ap.add_argument("--pair-blur", type=int, default=1, help="odd avg-pool before the paired L1")
    ap.add_argument("--sample-every", type=int, default=10)
    ap.add_argument("--resume", type=Path, help="fine-tune from a generator.pt")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    paired = args.lambda_pair > 0
    ds = PairDataset(args.pairs, paired=paired)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                    drop_last=True, pin_memory=args.device == "cuda")
    print(f"{len(ds)} pairs | {'paired' if paired else 'unpaired'} | device {args.device}", flush=True)

    model = CUTModel(ngf=args.ngf, ndf=args.ndf, n_blocks=args.n_blocks,
                     lambda_nce=args.lambda_nce, num_patches=args.num_patches).to(args.device)
    preview = next(iter(dl))
    model.materialize(preview["src"].to(args.device))
    if args.resume:
        ck = torch.load(args.resume, map_location=args.device, weights_only=False)
        for key, net in (("G", model.G), ("D", model.D), ("F", model.F)):
            if key in ck:
                net.load_state_dict(ck[key])
        print(f"resumed from {args.resume}")

    opt_g = torch.optim.Adam(list(model.G.parameters()) + list(model.F.parameters()),
                             lr=args.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(model.D.parameters(), lr=args.lr, betas=(0.5, 0.999))
    log = args.out / "losses.csv"
    keys = None
    for epoch in range(1, args.epochs + 1):
        t0, agg = time.time(), {}
        for batch in dl:
            src, tgt = batch["src"].to(args.device), batch["tgt"].to(args.device)
            opt_g.zero_grad()
            loss, fake, parts = model.g_loss(src, tgt)
            if paired:
                pair = paired_l1(fake, tgt, args.pair_blur)
                loss = loss + args.lambda_pair * pair
                parts["pair_l1"] = float(pair.detach())
            loss.backward()
            opt_g.step()
            opt_d.zero_grad()
            d = model.d_loss(tgt, fake)
            d.backward()
            opt_d.step()
            parts.update(total=float(loss.detach()), d=float(d.detach()))
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + v / len(dl)
        if keys is None:
            keys = sorted(agg)
            log.write_text("epoch," + ",".join(keys) + "\n")
        with log.open("a") as fh:
            fh.write(f"{epoch}," + ",".join(f"{agg[k]:.6f}" for k in keys) + "\n")
        print(f"epoch {epoch:4d}/{args.epochs} " + " ".join(f"{k}={agg[k]:.3f}" for k in keys)
              + f" ({time.time() - t0:.1f}s)", flush=True)

        if epoch % args.sample_every == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                fake = model.G(preview["src"].to(args.device)).cpu().numpy()
            np.savez_compressed(args.out / f"samples_ep{epoch:04d}.npz", src=preview["src"].numpy(),
                                fake=fake, tgt=preview["tgt"].numpy())
            torch.save({"G": model.G.state_dict(), "D": model.D.state_dict(),
                        "F": model.F.state_dict(), "epoch": epoch,
                        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}},
                       args.out / "generator.pt")
            model.train()
    print(f"done -> {args.out / 'generator.pt'}")


if __name__ == "__main__":
    main()
