"""
train.py
What:  4 GB GTX 1650-safe AMP training pipeline for RT1Lite with two-tier AdamW learning rates,
       cosine warm-up schedule, Rule-A physics regularization and precise BatchNorm recalibration.
Core:  load_trained_run, load_initial_run, compute_batch_loss, recalibrate_precise_bn,
       evaluate_loader
Shell: main (CLI parsing, params.yaml loading, DataLoader loops, CSV metrics and checkpoints)
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as nn_func
from torch.utils.data import DataLoader

from vh_vla.core.contracts import MlSpec, SystemConfig, invariant
from vh_vla.ml.rt1_lite import RT1Lite, overgrip_penalty
from vh_vla.ml.tokenizer_and_data import (
    ActionTokenizer,
    EpisodeWindowDataset,
    load_embeddings,
    load_training_split,
)

LOGGER = logging.getLogger(__name__)
DEFAULT_NUM_WORKERS = 2
DEFAULT_SEED = 0
OVERFIT_LOG_INTERVAL = 25
COSINE_HALF_SCALE = 0.5
JSON_INDENT = 2
ZERO_VALUE = 0


def _default_params_yaml() -> Path:
    """
    Purpose:    Resolves the default params.yaml path from repository root or installed vh_vla.
    Input:      None.
    Output:     Path to params.yaml.
    Complexity: O(d) time, O(1) memory, d = directory depth.
    Hazards:    Returns a fallback path if params.yaml is absent before CLI validation.
    """
    for parent in Path(__file__).resolve().parents:
        for candidate in (parent / "params.yaml", parent / "config" / "params.yaml"):
            if candidate.is_file():
                return candidate
    return Path("params.yaml")


def load_trained_run(
    run_dir: Path, checkpoint: str = "best.pt", device: str = "cpu"
) -> tuple[RT1Lite, ActionTokenizer, dict[str, Any]]:
    """
    Purpose:    Restores a trained RT1Lite checkpoint and ActionTokenizer from run_dir.
    Input:      run_dir Path, checkpoint filename str and target device str.
    Output:     (eval_model, tokenizer, raw_checkpoint_dict) tuple.
    Complexity: O(model parameters) load time and memory.
    Hazards:    FileNotFoundError if checkpoint does not exist.
    """
    ckpt = torch.load(Path(run_dir) / checkpoint, map_location=device, weights_only=False)
    model = RT1Lite(**ckpt["model_config"], pretrained=False)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ActionTokenizer.from_dict(ckpt["tokenizer"]), ckpt


def load_initial_run(
    run_dir: Path, data_tokenizer: ActionTokenizer, ml: MlSpec
) -> tuple[RT1Lite, ActionTokenizer]:
    """
    Purpose:    Restores best.pt of an earlier run to continue training on more data. The model
                keeps its own tokenizer, because its output bins only have meaning with it.
    Input:      run_dir Path, data_tokenizer ActionTokenizer covering all training folders and
                ml MlSpec from params.yaml.
    Output:     (model, checkpoint_tokenizer) tuple on CPU.
    Complexity: O(model parameters) load time and memory.
    Hazards:    ContractViolationError if the model shape differs from params.yaml or the new
                actions exceed the checkpoint's tokenizer bounds.
    """
    model, tokenizer, ckpt = load_trained_run(run_dir)
    # CONTRACT
    invariant(
        ckpt["model_config"] == RT1Lite.from_ml_spec(ml, pretrained=False).model_config(),
        f"--init-from {run_dir}: model settings differ from vla_ml in params.yaml",
    )
    invariant(
        tokenizer.covers(data_tokenizer),
        f"--init-from {run_dir}: its action bounds {tokenizer.low}..{tokenizer.high} do not cover "
        f"the training data {data_tokenizer.low}..{data_tokenizer.high}. "
        "Train without --init-from",
    )
    return model, tokenizer


def compute_batch_loss(
    model: RT1Lite,
    batch: dict[str, torch.Tensor],
    grip_centers: torch.Tensor,
    soft_carry_n: float,
    grip_dim_idx: int,
    device: torch.device,
    use_amp: bool,
    lambda_route: float,
    lambda_grip: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """
    Purpose:    Runs one FP16-autocast forward pass and computes exact FP32 action cross-entropy,
                auxiliary routing cross-entropy and Rule-A soft-block overgrip regularization.
    Input:      model RT1Lite, batch tensor dict, grip_centers (num_bins,), soft_carry_n float,
                grip_dim_idx int (arm_dof), device, use_amp bool, lambda_route and lambda_grip.
    Output:     (total_loss, loss_parts_dict, act_logits_f32, route_logits_f32).
    Complexity: O(forward + B * action_dim * num_bins).
    Hazards:    None.
    """
    frames = batch["frames"].to(device, non_blocking=True)
    states = batch["states"].to(device, non_blocking=True)
    prompt = batch["prompt"].to(device, non_blocking=True)
    tokens = batch["tokens"].to(device, non_blocking=True)
    r_lbl = batch["route_label"].to(device, non_blocking=True)
    cap_mask = batch["cap_active"].to(device, non_blocking=True)

    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        act_logits, route_logits = model.forward_with_route(frames, states, prompt)

    # CONTRACT
    act_f32 = act_logits.float()
    route_f32 = route_logits.float()
    ce_act = nn_func.cross_entropy(act_f32.reshape(-1, model.num_bins), tokens.reshape(-1))
    decided = r_lbl >= ZERO_VALUE
    ce_route = (
        nn_func.cross_entropy(route_f32[decided], r_lbl[decided])
        if bool(decided.any())
        else torch.zeros((), device=device)
    )
    l_grip = overgrip_penalty(act_f32[:, grip_dim_idx], grip_centers, cap_mask, soft_carry_n)
    total = ce_act + lambda_route * ce_route + lambda_grip * l_grip
    return total, {"ce": ce_act, "route": ce_route, "grip": l_grip}, act_f32, route_f32


@torch.no_grad()
def recalibrate_precise_bn(
    model: RT1Lite, clean_loader: DataLoader, device: torch.device, use_amp: bool, max_batches: int
) -> None:
    """
    Purpose:    Recomputes exact cumulative BatchNorm2d population statistics over unaugmented
                training frames while keeping Dropout disabled.
    Input:      model RT1Lite, clean_loader DataLoader, device, use_amp bool and max_batches int.
    Output:     None (updates BatchNorm2d running_mean and running_var in-place).
    Complexity: O(max_batches * forward).
    Hazards:    None.
    """
    bn_layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    saved_momenta = [bn.momentum for bn in bn_layers]
    was_train = model.training
    model.eval()
    for bn in bn_layers:
        bn.reset_running_stats()
        bn.momentum = None
        bn.train()
    for b_idx, batch in enumerate(clean_loader):
        if b_idx >= max_batches:
            break
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            model.forward(
                batch["frames"].to(device), batch["states"].to(device), batch["prompt"].to(device)
            )
    for bn, mom in zip(bn_layers, saved_momenta, strict=True):
        bn.momentum = mom
    model.train(was_train)


@torch.no_grad()
def evaluate_loader(
    model: RT1Lite,
    loader: DataLoader,
    grip_centers: torch.Tensor,
    soft_carry_n: float,
    grip_dim_idx: int,
    device: torch.device,
    use_amp: bool,
    lambda_route: float,
    lambda_grip: float,
) -> dict[str, float]:
    """
    Purpose:    Evaluates mean action CE, Rule-A overgrip penalty, token accuracy and routing
                accuracy over a DataLoader split.
    Input:      model, loader, grip_centers, soft_carry_n, grip_dim_idx, device, use_amp,
                lambda_route and lambda_grip.
    Output:     dict[str, float] containing ce, grip, tok_acc and route_acc.
    Complexity: O(N_val * forward).
    Hazards:    None.
    """
    model.eval()
    n_tot = r_tot = r_hit = tok_hit = ZERO_VALUE
    ce_sum = grip_sum = 0.0
    for batch in loader:
        _, parts, act_f32, route_f32 = compute_batch_loss(
            model,
            batch,
            grip_centers,
            soft_carry_n,
            grip_dim_idx,
            device,
            use_amp,
            lambda_route,
            lambda_grip,
        )
        bsz = int(act_f32.shape[0])
        n_tot += bsz
        ce_sum += float(parts["ce"].item()) * bsz
        grip_sum += float(parts["grip"].item()) * bsz
        tok_hit += int((act_f32.argmax(-1).cpu() == batch["tokens"]).sum().item())
        r_lbl = batch["route_label"]
        dec = r_lbl >= ZERO_VALUE
        if bool(dec.any()):
            r_tot += int(dec.sum().item())
            r_hit += int((route_f32.argmax(-1).cpu()[dec] == r_lbl[dec]).sum().item())
    n_safe = max(n_tot, 1)
    return {
        "ce": ce_sum / n_safe,
        "grip": grip_sum / n_safe,
        "tok_acc": tok_hit / (n_safe * model.action_dim),
        "route_acc": r_hit / max(r_tot, 1),
    }


def _run_overfit_check(
    model: RT1Lite,
    clean_loader: DataLoader,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    grip_centers: torch.Tensor,
    cfg: SystemConfig,
    device: torch.device,
    use_amp: bool,
    steps: int,
) -> None:
    """
    Purpose:    Verifies gradient flow by overfitting one clean mini-batch for steps updates.
    Input:      model, clean_loader, opt, scaler, grip_centers, cfg, device, use_amp and steps.
    Output:     None (prints step CE and token accuracy).
    Complexity: O(steps * forward_backward).
    Hazards:    None.
    """
    first_batch = next(iter(clean_loader))
    for step in range(1, steps + 1):
        loss, parts, logits, _ = compute_batch_loss(
            model,
            first_batch,
            grip_centers,
            float(cfg.soft_carry_force),
            cfg.arm_dof,
            device,
            use_amp,
            cfg.ml.lambda_route,
            0.0,
        )
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.ml.grad_clip_norm)
        scaler.step(opt)
        scaler.update()
        if step == 1 or step % OVERFIT_LOG_INTERVAL == ZERO_VALUE:
            acc = float((logits.argmax(-1).cpu() == first_batch["tokens"]).float().mean())
            LOGGER.info("overfit step %3d | CE=%.4f | acc=%.3f", step, parts["ce"].item(), acc)


def _parse_args() -> argparse.Namespace:
    """
    Purpose:    Parses training CLI flags, leaving numeric hyperparameters None so params.yaml
                acts as the single source of truth unless explicitly overridden.
    Input:      None (reads sys.argv).
    Output:     argparse.Namespace.
    Complexity: O(1) time, O(1) memory.
    Hazards:    None.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-dir",
        nargs="+",
        default=["/workspace/data/train"],
        help="recording folders, base recording first, DAgger rounds after it",
    )
    parser.add_argument(
        "--init-from", default=None, help="run folder whose best.pt is trained further"
    )
    parser.add_argument("--embeddings", default="/workspace/data/prompt_embeddings.npz")
    parser.add_argument("--params", default=str(_default_params_yaml()))
    parser.add_argument("--runs-root", default="/workspace/data/runs")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr-new", type=float, default=None)
    parser.add_argument("--lr-backbone", type=float, default=None)
    parser.add_argument("--lambda-route", type=float, default=None)
    parser.add_argument("--lambda-grip", type=float, default=None)
    parser.add_argument("--workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--overfit-one-batch", type=int, default=ZERO_VALUE)
    return parser.parse_args()


def main() -> None:
    """
    Purpose:    Loads params.yaml and datasets, trains RT1Lite with AMP + precise BN and persists
                best/last checkpoints and per-epoch CSV metrics.
    Input:      None (reads CLI arguments via _parse_args).
    Output:     None.
    Complexity: O(epochs * N_train * forward_backward).
    Hazards:    ContractViolationError on invalid params.yaml, an empty dataset split or an
                --init-from run that does not fit the data or would be overwritten.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = _parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    cfg = SystemConfig.from_yaml(Path(args.params))
    ml = cfg.ml
    epochs = ml.epochs if args.epochs is None else args.epochs
    batch_size = ml.batch_size if args.batch_size is None else args.batch_size
    lr_new = ml.head_lr if args.lr_new is None else args.lr_new
    lr_backbone = ml.backbone_lr if args.lr_backbone is None else args.lr_backbone
    lambda_route = ml.lambda_route if args.lambda_route is None else args.lambda_route
    lambda_grip = ml.lambda_grip if args.lambda_grip is None else args.lambda_grip

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    run_dir = Path(args.runs_root) / args.run_name
    train_dirs = [Path(d) for d in args.train_dir]
    tokenizer = ActionTokenizer.from_limits_files(
        [d / "action_limits.json" for d in train_dirs], ml
    )
    model: RT1Lite | None = None
    if args.init_from is not None:
        # NEGATIVE SPACE
        invariant(
            Path(args.init_from).resolve() != run_dir.resolve(),
            "--init-from and --run-name name the same run, which would overwrite it",
        )
        model, tokenizer = load_initial_run(Path(args.init_from), tokenizer, ml)
    embeds = load_embeddings(Path(args.embeddings), whiten=True)
    train_eps, val_eps = load_training_split(
        train_dirs, cfg.arm_dof, ml.val_split_ratio, args.seed
    )

    train_ds = EpisodeWindowDataset(train_eps, tokenizer, embeds, ml, augment=True)
    clean_ds = EpisodeWindowDataset(train_eps, tokenizer, embeds, ml, augment=False)
    val_ds = EpisodeWindowDataset(val_eps, tokenizer, embeds, ml, augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=args.workers, drop_last=True
    )
    clean_loader = DataLoader(
        clean_ds, batch_size=batch_size, shuffle=True, num_workers=args.workers
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=args.workers)

    if model is None:
        model = RT1Lite.from_ml_spec(ml, pretrained=not args.no_pretrained)
    model = model.to(device)
    bb_params, head_params = model.parameter_groups()
    opt = torch.optim.AdamW(
        [{"params": bb_params, "lr": lr_backbone}, {"params": head_params, "lr": lr_new}],
        weight_decay=ml.weight_decay,
    )
    grip_centers = torch.tensor(
        tokenizer.bin_centers(cfg.arm_dof), dtype=torch.float32, device=device
    )
    soft_carry_n = float(cfg.soft_carry_force)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    if args.overfit_one_batch > ZERO_VALUE:
        _run_overfit_check(
            model,
            clean_loader,
            opt,
            scaler,
            grip_centers,
            cfg,
            device,
            use_amp,
            args.overfit_one_batch,
        )
        return

    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = max(1, round(ml.warmup_ratio * total_steps))

    def lr_mult(step_idx: int) -> float:
        """
        Purpose:    Computes linear warm-up followed by cosine decay learning-rate multiplier.
        Input:      step_idx int, 0-based optimizer step count.
        Output:     float multiplier in [0.0, 1.0].
        Complexity: O(1) time, O(1) memory.
        Hazards:    None.
        """
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        prog = (step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return COSINE_HALF_SCALE * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_mult)
    run_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(run_dir / "tokenizer.json")
    resolved_cfg = {
        **vars(args),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr_new": lr_new,
        "lr_backbone": lr_backbone,
        "lambda_route": lambda_route,
        "lambda_grip": lambda_grip,
        "warmup_steps": warmup_steps,
    }
    (run_dir / "train_config.json").write_text(
        json.dumps(resolved_cfg, indent=JSON_INDENT), encoding="utf-8"
    )

    best_val_ce = float("inf")
    with (run_dir / "log.csv").open("w", newline="", encoding="utf-8") as log_fh:
        writer = csv.writer(log_fh)
        writer.writerow(["epoch", "val_ce", "val_grip", "val_tok_acc", "val_route_acc"])

        for epoch in range(1, epochs + 1):
            model.train()
            for batch in train_loader:
                loss, _, _, _ = compute_batch_loss(
                    model,
                    batch,
                    grip_centers,
                    soft_carry_n,
                    cfg.arm_dof,
                    device,
                    use_amp,
                    lambda_route,
                    lambda_grip,
                )
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), ml.grad_clip_norm)
                scaler.step(opt)
                scaler.update()
                sched.step()

            recalibrate_precise_bn(model, clean_loader, device, use_amp, ml.precise_bn_batches)
            val_m = evaluate_loader(
                model,
                val_loader,
                grip_centers,
                soft_carry_n,
                cfg.arm_dof,
                device,
                use_amp,
                lambda_route,
                lambda_grip,
            )
            writer.writerow(
                [epoch, val_m["ce"], val_m["grip"], val_m["tok_acc"], val_m["route_acc"]]
            )
            log_fh.flush()
            LOGGER.info(
                "Epoch %02d/%02d | val_ce=%.4f | tok_acc=%.3f | route_acc=%.3f | overgrip_n=%.4f",
                epoch,
                epochs,
                val_m["ce"],
                val_m["tok_acc"],
                val_m["route_acc"],
                val_m["grip"],
            )

            payload = {
                "epoch": epoch,
                "model": model.state_dict(),
                "model_config": model.model_config(),
                "tokenizer": tokenizer.to_dict(),
                "val_metrics": val_m,
            }
            torch.save(payload, run_dir / "last.pt")
            if val_m["ce"] < best_val_ce:
                best_val_ce = val_m["ce"]
                torch.save(payload, run_dir / "best.pt")


if __name__ == "__main__":
    main()
