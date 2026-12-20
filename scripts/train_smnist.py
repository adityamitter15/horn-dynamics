"""Train HORN, GRU or LSTM classifiers on sequential MNIST (one pixel per step).

One process (GPU if there is one, else CPU):

    python scripts/train_smnist.py --model horn --size 2.5k --ensemble 3

Several GPUs on one node with DistributedDataParallel:

    torchrun --nproc_per_node=2 scripts/train_smnist.py --model horn --size 2.5k --ensemble 3 --amp

--batch-size is the global batch. Each of the N processes gets batch-size / N
examples per step and DDP averages the gradients, so a run makes the same updates
however many processes it is spread over.

Files written to --out:

    config.json    arguments, sizes, each member's omega, gamma and alpha, environment
    log.jsonl      one line per epoch: training loss and validation accuracy per
                   member, epoch time, sequences per second, peak GPU memory
    summary.json   per member: best validation epoch, test accuracy at that epoch, and the
                   period (in steps) and damping of every node at that epoch
    best.pt        parameters of every member at its best validation epoch
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # so the script runs from a fresh clone without installing

from horndyn.model import MATCHED_SIZES, build_model, count_params  # noqa: E402
from horndyn.tasks import mnist_splits, pixel_permutation, synthetic_splits, to_sequence  # noqa: E402
from horndyn.training import clip_by_member, fmt_time, git_commit, keep_member, parse_list  # noqa: E402

DEFAULT_OMEGA = 2 * math.pi / 28


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train on sequential MNIST.")
    p.add_argument("--model", choices=["horn", "gru", "lstm"], default="horn")
    p.add_argument("--size", choices=sorted(MATCHED_SIZES), default="2.5k",
                   help="parameter budget; picks the hidden size from MATCHED_SIZES")
    p.add_argument("--nodes", type=int, help="hidden size (overrides --size)")
    p.add_argument("--ensemble", type=int,
                   help="HORNs trained side by side (default: length of the longest list below, else 1)")
    p.add_argument("--omega", default=str(DEFAULT_OMEGA),
                   help="natural frequency in radians per step: one value, or a comma list with one per member")
    p.add_argument("--gamma", default="0.01", help="damping: one value or a comma list")
    p.add_argument("--alpha", default="0.04", help="input gain: one value or a comma list")
    p.add_argument("--grid", action="store_true",
                   help="one member for every (omega, gamma) pair of the two lists")
    p.add_argument("--omega-spread", type=float, default=1.0,
                   help="heterogeneous frequencies: each node gets its member's omega times a factor "
                        "drawn log-uniformly from [1/S, S]")
    p.add_argument("--learn", default="",
                   help="oscillator settings to train per node: a comma list of omega, gamma and alpha")
    p.add_argument("--min-period", type=float,
                   help="keep learned oscillators from getting faster than this many steps per period "
                        "(below about 3.2 the update is unstable)")
    p.add_argument("--h", type=float, default=1.0, help="integration step")
    p.add_argument("--long-memory", action="store_true",
                   help="GRU and LSTM only: start the gates with memories of 1 to 784 steps")
    p.add_argument("--permuted", action="store_true", help="permuted sequential MNIST")
    p.add_argument("--perm-seed", type=int, default=0, help="seed of the fixed pixel permutation")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64, help="global batch, split across processes")
    p.add_argument("--eval-batch-size", type=int, default=500)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--cosine", action="store_true",
                   help="warm the learning rate up over 2%% of the steps, then lower it to 0 along a cosine")
    p.add_argument("--clip", type=float, help="clip the gradient norm of each model (default: no clipping)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--amp", action="store_true",
                   help="mixed precision (float16 on GPU, bfloat16 on CPU); the oscillator state stays float32")
    p.add_argument("--compile", action="store_true", help="torch.compile the HORN step")
    p.add_argument("--limit-train", type=int, help="use only the first N training images")
    p.add_argument("--val-size", type=int, default=1000, help="training images held out for validation")
    p.add_argument("--skip-test", action="store_true",
                   help="do not touch the test set (for runs that are used to choose settings)")
    p.add_argument("--synthetic", action="store_true", help="synthetic data instead of MNIST (no download)")
    p.add_argument("--data", default=str(REPO / "data"), help="where MNIST is stored")
    p.add_argument("--workers", type=int, default=2, help="data loader workers per process")
    p.add_argument("--out", help="output folder (default: results/smnist/<run name>)")
    return p.parse_args(argv)


# ---------------------------------------------------------------- settings


def member_settings(args):
    """Ensemble size and the omega, gamma and alpha of each member (lists of length K)."""
    omega, gamma, alpha = parse_list(args.omega), parse_list(args.gamma), parse_list(args.alpha)
    if args.grid:
        omega, gamma = [w for w in omega for _ in gamma], [g for _ in omega for g in gamma]
    k = args.ensemble or max(len(omega), len(gamma), len(alpha))

    def stretch(values, name):
        if len(values) == 1:
            return values * k
        if len(values) == k:
            return values
        raise SystemExit(f"--{name} has {len(values)} values but the ensemble has {k} members")

    return k, stretch(omega, "omega"), stretch(gamma, "gamma"), stretch(alpha, "alpha")


def omega_table(omega: list[float], n: int, spread: float, seed: int) -> torch.Tensor:
    """[K, n] natural frequencies. With spread S > 1 each node's frequency is the
    member's omega times a factor drawn log-uniformly from [1/S, S]."""
    table = torch.tensor(omega)[:, None].repeat(1, n)
    if spread > 1:
        gen = torch.Generator().manual_seed(seed)
        table = table * spread ** (2 * torch.rand(len(omega), n, generator=gen) - 1)
    return table


def run_name(args, n_hidden, k) -> str:
    name = f"{args.model}{n_hidden}_k{k}_seed{args.seed}"
    if args.permuted:
        name += "_perm"
    if args.omega_spread > 1:
        name += f"_spread{args.omega_spread:g}"
    if args.synthetic:
        name += "_synthetic"
    return name


# ---------------------------------------------------------------- processes and data


def setup_distributed():
    """(rank, world size, device). Uses DDP when started by torchrun, which sets RANK."""
    if "RANK" not in os.environ:
        return 0, 1, torch.device("cuda" if torch.cuda.is_available() else "cpu")
    local_rank = int(os.environ["LOCAL_RANK"])
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")
        device = torch.device("cuda", local_rank)
    else:
        dist.init_process_group("gloo")
        device = torch.device("cpu")
    return dist.get_rank(), dist.get_world_size(), device


def load_splits(args, rank, world):
    if args.synthetic:
        train, val, test = synthetic_splits(args.limit_train or 2048, 256, 256, seed=0)
    else:
        if rank == 0:  # download once, then the other processes read the files
            train, val, test = mnist_splits(args.data, args.val_size, download=True)
        if world > 1:
            dist.barrier()
        if rank != 0:
            train, val, test = mnist_splits(args.data, args.val_size, download=False)
    if args.limit_train:
        train = Subset(train, range(min(args.limit_train, len(train))))
    return train, val, test


def make_loaders(train, val, test, args, rank, world, device):
    pin = device.type == "cuda"
    workers = dict(num_workers=args.workers, pin_memory=pin, persistent_workers=args.workers > 0)
    # The same sampler with one process or many: process r takes every world-th index
    # of one shuffled order, so the union of a step's batches is the same global batch.
    sampler = DistributedSampler(train, num_replicas=world, rank=rank, shuffle=True,
                                 seed=args.seed, drop_last=True)
    train_dl = DataLoader(train, batch_size=args.batch_size // world, sampler=sampler,
                          drop_last=True, **workers)

    # Evaluation: each process scores every world-th example (no padding) and the
    # counts are summed across processes afterwards.
    def shard(ds):
        return Subset(ds, range(rank, len(ds), world))

    val_dl = DataLoader(shard(val), batch_size=args.eval_batch_size, **workers)
    test_dl = DataLoader(shard(test), batch_size=args.eval_batch_size, **workers)
    return train_dl, sampler, val_dl, test_dl


# ---------------------------------------------------------------- training and evaluation


def autocast(device, enabled):
    if not enabled:
        return nullcontext()
    dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    return torch.autocast(device.type, dtype=dtype)


def member_losses(logits, labels, reduction="mean"):
    """Cross-entropy of each member: logits [K, B, C], labels [B] -> [K]."""
    k, b, c = logits.shape
    ce = F.cross_entropy(logits.reshape(k * b, c).float(), labels.repeat(k), reduction="none")
    ce = ce.view(k, b)
    return ce.mean(1) if reduction == "mean" else ce.sum(1)


def learning_rate_factor(step, total, warmup_share=0.02):
    """Linear warm-up, then a cosine from 1 down to 0 at the last step."""
    warmup = max(1, round(warmup_share * total))
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train_epoch(net, model, loader, opt, schedule, scaler, perm, device, args, epoch, rank, world, k):
    """One pass over the training set. Returns the mean training loss of each member [K]."""
    net.train()
    loss_sum = torch.zeros(k, device=device)
    n_batches = len(loader)
    report_every = max(1, n_batches // 10)
    seqs_per_batch = loader.batch_size * world
    start = time.time()
    for i, (images, labels) in enumerate(loader):
        u = to_sequence(images.to(device, non_blocking=True), perm)
        labels = labels.to(device, non_blocking=True)
        with autocast(device, args.amp):
            losses = member_losses(net(u), labels)
        opt.zero_grad(set_to_none=True)
        # Members share no parameters and AdamW is elementwise, so the sum trains
        # K independent models (see tests/test_model.py).
        scaler.scale(losses.sum()).backward()
        if args.clip:
            scaler.unscale_(opt)
            if args.model == "horn":
                clip_by_member(net, args.clip)
            else:
                torch.nn.utils.clip_grad_norm_(net.parameters(), args.clip)
        scaler.step(opt)
        scaler.update()
        if args.model == "horn" and args.min_period:
            model.limit_periods(args.min_period)
        if schedule:
            schedule.step()
        loss_sum += losses.detach()

        done = i + 1
        if rank == 0 and (done % report_every == 0 or done == n_batches):
            elapsed = time.time() - start
            mean_loss = loss_sum.mean().item() / done
            whose = " (rank 0)" if world > 1 else ""
            print(f"  epoch {epoch}/{args.epochs} [{done:>{len(str(n_batches))}}/{n_batches}] "
                  f"{100 * done / n_batches:3.0f}%  loss{whose} {mean_loss:.4f}  "
                  f"{done * seqs_per_batch / elapsed:7.1f} seq/s  "
                  f"eta {fmt_time(elapsed / done * (n_batches - done))}", flush=True)

    loss_mean = loss_sum / n_batches
    if world > 1:
        dist.all_reduce(loss_mean)
        loss_mean /= world
    return loss_mean.tolist()


@torch.no_grad()
def evaluate(model, loader, perm, device, args, world, k):
    """Accuracy and mean loss of each member over a (sharded) dataset."""
    model.eval()
    correct = torch.zeros(k, device=device, dtype=torch.float64)
    loss_sum = torch.zeros(k, device=device, dtype=torch.float64)
    count = torch.zeros(1, device=device, dtype=torch.float64)
    for images, labels in loader:
        u = to_sequence(images.to(device, non_blocking=True), perm)
        labels = labels.to(device, non_blocking=True)
        with autocast(device, args.amp):
            logits = model(u).float()
        loss_sum += member_losses(logits, labels, reduction="sum").double()
        correct += (logits.argmax(-1) == labels).sum(1).double()
        count += labels.numel()
    if world > 1:
        for t in (correct, loss_sum, count):
            dist.all_reduce(t)
    return (correct / count).tolist(), (loss_sum / count).tolist()


def peak_memory_mb(device, world):
    if device.type != "cuda":
        return None
    peak = torch.tensor(torch.cuda.max_memory_allocated(device) / 2 ** 20, device=device)
    if world > 1:
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    return round(peak.item(), 1)


# ---------------------------------------------------------------- main


def main(argv=None):
    args = parse_args(argv)
    rank, world, device = setup_distributed()
    if args.batch_size % world:
        raise SystemExit(f"--batch-size {args.batch_size} does not split over {world} processes")
    k, omegas, gammas, alphas = member_settings(args)
    if args.model != "horn" and k > 1:
        raise SystemExit("GRU and LSTM train one model per run: use separate runs with different --seed")
    n_hidden = args.nodes or MATCHED_SIZES[args.size][args.model]
    out = Path(args.out) if args.out else REPO / "results" / "smnist" / run_name(args, n_hidden, k)

    torch.manual_seed(args.seed)
    if args.model == "horn":
        model = build_model("horn", 1, n_hidden, 10, ensemble=k, h=args.h, alpha=alphas, gamma=gammas,
                            omega=omega_table(omegas, n_hidden, args.omega_spread, args.seed), seed=args.seed,
                            learn=[name for name in args.learn.split(",") if name])
        if args.compile:
            model.compile_step()
    else:
        model = build_model(args.model, 1, n_hidden, 10, memory_steps=784 if args.long_memory else None)
    model.to(device)
    net = model
    if world > 1:
        net = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None)

    train, val, test = load_splits(args, rank, world)
    train_dl, sampler, val_dl, test_dl = make_loaders(train, val, test, args, rank, world, device)
    perm = pixel_permutation(args.perm_seed).to(device) if args.permuted else None
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    schedule = None
    if args.cosine:
        total = args.epochs * len(train_dl)
        schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: learning_rate_factor(step, total))
    scaler = torch.amp.GradScaler(device.type, enabled=args.amp and device.type == "cuda")

    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor() or "cpu"
    config = {
        "args": {name: value for name, value in vars(args).items() if name not in ("data", "out")}, "run": out.name, "git_commit": git_commit(),
        "world_size": world, "device": device_name, "torch": torch.__version__,
        "python": platform.python_version(), "n_hidden": n_hidden, "ensemble": k,
        "params_per_model": count_params(model),
        "members": [{"omega": w, "gamma": g, "alpha": a} for w, g, a in zip(omegas, gammas, alphas)],
        "train_size": len(train), "val_size": len(val), "test_size": len(test),
        "steps_per_epoch": len(train_dl),
    }
    log = None
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(config, indent=2))
        log = open(out / "log.jsonl", "w")
        print(f"{out.name}: {args.model} with {n_hidden} units, {config['params_per_model']} parameters "
              f"per model, {k} member(s), {world} process(es) on {device_name}")
        print(f"train {len(train)}, val {len(val)}, test {len(test)}, "
              f"{len(train_dl)} steps per epoch of {args.batch_size} sequences", flush=True)

    best_acc, best_epoch = [-1.0] * k, [0] * k
    best_state = {name: t.detach().clone() for name, t in model.state_dict().items()}
    run_start = time.time()
    for epoch in range(1, args.epochs + 1):
        sampler.set_epoch(epoch)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        sync(device)
        start = time.time()
        train_loss = train_epoch(net, model, train_dl, opt, schedule, scaler, perm, device, args, epoch, rank, world, k)
        sync(device)
        epoch_time = time.time() - start
        val_acc, val_loss = evaluate(model, val_dl, perm, device, args, world, k)

        for m in range(k):
            if val_acc[m] > best_acc[m]:
                best_acc[m], best_epoch[m] = val_acc[m], epoch
                keep_member(best_state, model, m, k)

        row = {
            "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc,
            "epoch_time_s": round(epoch_time, 3),
            "seqs_per_s": round(len(train_dl) * train_dl.batch_size * world / epoch_time, 1),
            "peak_mem_mb": peak_memory_mb(device, world),
        }
        if rank == 0:
            log.write(json.dumps(row) + "\n")
            log.flush()
            members = " ".join(f"{a:.4f}" for a in val_acc)
            print(f"epoch {epoch}/{args.epochs}  loss {statistics.mean(train_loss):.4f}  "
                  f"val acc {statistics.mean(val_acc):.4f} (members {members})  "
                  f"{epoch_time:.1f} s  {row['seqs_per_s']:.0f} seq/s"
                  + (f"  peak {row['peak_mem_mb']:.0f} MB" if row["peak_mem_mb"] else ""), flush=True)

    model.load_state_dict(best_state)
    test_acc, test_loss = [None] * k, [None] * k
    if not args.skip_test:
        test_acc, test_loss = evaluate(model, test_dl, perm, device, args, world, k)

    if rank == 0:
        log.close()
        summary = {
            "run": out.name, "total_time_s": round(time.time() - run_start, 1),
            "best_val_acc_mean": statistics.mean(best_acc),
            "test_acc_mean": None if args.skip_test else statistics.mean(test_acc),
            "test_acc_sd": None if args.skip_test else statistics.stdev(test_acc) if k > 1 else 0.0,
            "members": [{**config["members"][m], "best_epoch": best_epoch[m], "best_val_acc": best_acc[m],
                         "test_acc": test_acc[m], "test_loss": test_loss[m]} for m in range(k)],
        }
        if args.model == "horn":
            _, omega, gamma = model.oscillators()
            for m, member in enumerate(summary["members"]):
                member["period_steps"] = [round(2 * math.pi / w, 3) for w in omega[m].tolist()]
                member["damping"] = [round(g, 6) for g in gamma[m].tolist()]
        (out / "summary.json").write_text(json.dumps(summary))
        torch.save(best_state, out / "best.pt")
        print("best validation accuracy: " + " ".join(f"{a:.4f}" for a in best_acc))
        if not args.skip_test:
            print("test accuracy at best validation epoch: "
                  + " ".join(f"{a:.4f}" for a in test_acc)
                  + f"  (mean {summary['test_acc_mean']:.4f}, sd {summary['test_acc_sd']:.4f})")
        print(f"wrote {out}", flush=True)

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
