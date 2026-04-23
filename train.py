"""
MQC QRL Pulse Optimization – Training Script
==============================================
Orchestrates the QRL training loop for modular quantum pulse optimization.

Usage
-----
    python train.py --delay 2.0 --n_epochs 200
    python train.py --delay 0.0 2.0 5.0 --compare    # comparison sweep
    python train.py --no_dla                           # unconstrained search
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from datetime import datetime
from pathlib import Path

import jax
import jax.numpy as jnp
import pennylane.numpy as pnp

from config import default_config
from qrl import QRLTrainer


# ═══════════════════════════════════════════════════════════════════════
# Artifact Helpers
# ═══════════════════════════════════════════════════════════════════════

def _save_config(config, run_dir: Path):
    """Persist the run config as a human-readable JSON."""
    cfg_dict = {
        k: (v if not hasattr(v, 'tolist') else v.tolist())
        for k, v in config._asdict().items()
    }
    with open(run_dir / "config.json", "w") as f:
        json.dump(cfg_dict, f, indent=2, default=str)


def _save_summary(run_dir: Path, eval_result: dict, best_fidelity: float,
                  elapsed: float, config, mode: str):
    """Persist a run summary JSON for easy comparison across runs."""
    summary = {
        "mode":              mode,
        "delay_ns":          config.delay_ns,
        "n_epochs":          config.n_epochs,
        "n_episodes":        config.n_episodes,
        "n_pqc_layers":      config.n_pqc_layers,
        "learning_rate":     config.learning_rate,
        "damping_gamma":     config.damping_gamma,
        "dla_guided":        config.dla_guided,
        # Training results
        "best_train_fidelity": best_fidelity,
        "final_avg_fidelity":  eval_result["avg_fidelity"],
        "final_min_fidelity":  eval_result["min_fidelity"],
        "final_max_fidelity":  eval_result["max_fidelity"],
        "total_time_s":        round(elapsed, 1),
    }
    with open(run_dir / "run_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


def train(
    delay_ns: float = 2.0,
    n_epochs: int | None = None,
    dla_guided: bool = True,
    seed: int = 42,
    log_dir: str = "results",
    snapshot_interval: int = 10,
    run_suffix: str = "",
):
    """Run QRL training for a given communication delay.

    Parameters
    ----------
    delay_ns : float
        Short-range communication delay in nanoseconds.
    n_epochs : int, optional
        Override default training epochs.
    dla_guided : bool
        Enable DLA-constrained action space.
    seed : int
        Random seed.
    log_dir : str
        Directory for saving logs.
    """
    config = default_config(delay_ns=delay_ns)
    if n_epochs is not None:
        config = config._replace(n_epochs=n_epochs)
    config = config._replace(dla_guided=dla_guided)

    mode = "DLA-guided" if dla_guided else "Unconstrained"
    print("=" * 60)
    print(f" MQC QRL Pulse Optimization — PQC Training")
    print(f" Delay: {config.delay_ns} ns | Epochs: {config.n_epochs}")
    print(f" Mode: {mode} | Damping γ: {config.damping_gamma}")
    print("=" * 60)

    # ── QRL Trainer ────────────────────────────────────────────────────
    trainer = QRLTrainer(config=config, seed=seed)

    # ── Logging setup ──────────────────────────────────────────────────
    mode = "DLA-guided" if dla_guided else "Unconstrained"
    suffix = "dla" if dla_guided else "random"
    
    dir_name = f"delay_{delay_ns:.1f}ns_{suffix}"
    if run_suffix:
        dir_name += f"_{run_suffix}"
    
    run_dir = Path(log_dir) / dir_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save config snapshot at start of run
    _save_config(config, run_dir)

    # Snapshots directory for visualization
    snap_dir = run_dir / "snapshots"
    snap_dir.mkdir(exist_ok=True)

    csv_path = run_dir / "training_log.csv"
    csv_columns = [
        "epoch", "fidelity", "fidelity_std", "fidelity_min", "fidelity_max",
        "cost", "grad_norm", "learning_rate", "time_elapsed",
        # Pulse waveform stats (mean over segments per epoch)
        "pulse_ampl_mean", "pulse_ampl_std",
        "pulse_phase_mean", "pulse_phase_offset_mean",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(csv_columns)

    from tqdm import tqdm

    # ── Training loop ──────────────────────────────────────────────────
    start_time = time.time()
    best_fidelity = 0.0

    pbar = tqdm(range(1, config.n_epochs + 1), desc=f"Training ({mode})")
    for epoch in pbar:
        metrics = trainer.train_step()
        elapsed = time.time() - start_time
        current_lr = float(trainer.lr_schedule(epoch))

        # Update progress bar
        pbar.set_postfix({
            "Fid":  f"{metrics['fidelity']:.4f}",
            "Best": f"{best_fidelity:.4f}",
            "∇":    f"{metrics['grad_norm']:.3f}",
            "LR":   f"{current_lr:.4f}",
        })

        # Log all metrics to CSV
        pulse_prog = trainer.get_pulse_program()
        pulse_actions = pulse_prog["actions"]
        ampls   = [a["amplitude"]    for a in pulse_actions]
        phases  = [a["phase_A"]      for a in pulse_actions]
        offsets = [a["phase_offset"] for a in pulse_actions]
        import numpy as _np
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch,
                f"{metrics['fidelity']:.6f}",
                f"{metrics['fidelity_std']:.6f}",
                f"{metrics['fidelity_min']:.6f}",
                f"{metrics['fidelity_max']:.6f}",
                f"{metrics['cost']:.6f}",
                f"{metrics['grad_norm']:.6f}",
                f"{current_lr:.6f}",
                f"{elapsed:.1f}",
                f"{_np.mean(ampls):.6f}",
                f"{_np.std(ampls):.6f}",
                f"{_np.mean(phases):.6f}",
                f"{_np.mean(offsets):.6f}",
            ])

        # Print periodic summary
        if epoch % config.eval_interval == 0 or epoch == 1:
            pbar.write(
                f"  Epoch {epoch:>4d}/{config.n_epochs} | "
                f"Fidelity={metrics['fidelity']:.4f} ± {metrics['fidelity_std']:.4f} "
                f"[{metrics['fidelity_min']:.4f}, {metrics['fidelity_max']:.4f}] | "
                f"∇={metrics['grad_norm']:.3f} | "
                f"Time={elapsed:.0f}s"
            )

        # Track best & save snapshots
        if metrics["fidelity"] > best_fidelity:
            best_fidelity = metrics["fidelity"]
            jnp.save(str(run_dir / "best_params.npy"), trainer.params)

        if snapshot_interval > 0 and (epoch % snapshot_interval == 0 or epoch == 1):
            jnp.save(str(snap_dir / f"params_epoch_{epoch:04d}.npy"), trainer.params)

    # ── Final save ─────────────────────────────────────────────────────
    jnp.save(str(run_dir / "final_params.npy"), trainer.params)

    # ── Final evaluation ──
    print(f"\n  Running final evaluation on the BEST policy found...")
    best_params_path = run_dir / "best_params.npy"
    if best_params_path.exists():
        trainer.params = jnp.load(str(best_params_path))

    # Save final optimized pulse waveform (per-segment)
    pulse_prog = trainer.get_pulse_program()
    pulse_csv_path = run_dir / "pulse_waveform.csv"
    with open(pulse_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["segment", "time_ns", "amplitude_GHz", "phase_rad", "phase_offset_rad"])
        seg_dur = config.pulse_duration / config.n_segments
        for s, a in enumerate(pulse_prog["actions"]):
            t = s * seg_dur + seg_dur / 2
            writer.writerow([s, f"{t:.4f}", f"{a['amplitude']:.6f}",
                             f"{a['phase_A']:.6f}", f"{a['phase_offset']:.6f}"])
    print(f"  Pulse waveform saved to {pulse_csv_path}")


    eval_result = trainer.evaluate(n_states=config.n_eval_states)
    total_elapsed = time.time() - start_time

    print(f"  Final avg fidelity:    {eval_result['avg_fidelity']:.6f}")
    print(f"  Anchor state fidelity: {eval_result['anchor_fidelity']:.6f}  (basis+Bell, 10 states)")
    print(f"  Min / Max fidelity:    {eval_result['min_fidelity']:.6f} / {eval_result['max_fidelity']:.6f}")
    print(f"  Best training fidelity: {best_fidelity:.6f}")
    print(f"  Total time: {total_elapsed:.0f}s")
    print(f"  Results saved to {run_dir}")

    # Save per-state fidelity CSV (Experiment 3: State-independence verification)
    state_csv_path = run_dir / "state_fidelity.csv"
    with open(state_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["state_label", "state_type", "fidelity",
                         "delay_ns", "damping_gamma", "mode"])
        for label, fid in eval_result.get("per_state", []):
            stype = "anchor" if not label.startswith("haar") else "haar_random"
            writer.writerow([label, stype, f"{fid:.6f}",
                             config.delay_ns, config.damping_gamma, mode])
    print(f"  Per-state fidelity saved to {state_csv_path}")

    # Save run summary JSON
    _save_summary(run_dir, eval_result, best_fidelity, total_elapsed, config, mode)


    return trainer, eval_result


def compare_dla_vs_random(delay_ns: float = 2.0, n_epochs: int = 200, seed: int = 42):
    """Compare DLA-guided vs unconstrained QRL training."""
    print("\n" + "=" * 60)
    print(" COMPARISON: DLA-Guided vs Unconstrained Search")
    print("=" * 60)

    # Create a unified timestamp for this comparison
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # DLA-guided
    print("\n[1/2] Training with DLA guidance...")
    _, dla_result = train(delay_ns=delay_ns, n_epochs=n_epochs,
                          dla_guided=True, seed=seed, run_suffix=timestamp)

    # Unconstrained
    print("\n[2/2] Training without DLA guidance...")
    _, random_result = train(delay_ns=delay_ns, n_epochs=n_epochs,
                             dla_guided=False, seed=seed, run_suffix=timestamp)

    print("\n" + "=" * 60)
    print(" COMPARISON RESULTS")
    print("=" * 60)
    print(f"  DLA-guided fidelity:     {dla_result['avg_fidelity']:.6f}")
    print(f"  Unconstrained fidelity:  {random_result['avg_fidelity']:.6f}")
    print(f"  Improvement:             {(dla_result['avg_fidelity'] - random_result['avg_fidelity']):.6f}")
    print("=" * 60)



# ═══════════════════════════════════════════════════════════════════════
# Multi-Seed Strategy (escape local minima via random restarts)
# ═══════════════════════════════════════════════════════════════════════

def multi_seed_train(
    delay_ns: float = 2.0,
    n_epochs: int = 300,
    n_seeds: int = 5,
    warmup_epochs: int = 30,
    log_dir: str = "results",
):
    """Run warmup with multiple seeds, then full training from the best seed.

    Strategy
    --------
    1. Run `warmup_epochs` for each of `n_seeds` independent random seeds.
    2. Pick the seed with the highest fidelity after warmup.
    3. Continue the best seed's training for the remaining epochs.

    This efficiently escapes local minima caused by unlucky initialization
    without changing the core learning algorithm.
    """
    from config import default_config
    from qrl import QRLTrainer
    import jax.numpy as jnp
    import pennylane as qml

    print("=" * 60)
    print(f" Multi-Seed Warmup: {n_seeds} seeds × {warmup_epochs} warmup epochs")
    print(f" Then: full training for {n_epochs - warmup_epochs} more epochs")
    print("=" * 60)

    config = default_config(delay_ns=delay_ns)
    target = jnp.array(qml.CNOT(wires=[0, 1]).matrix())

    best_seed = None
    best_fidelity = -1.0
    best_params = None

    # ── Phase 1: Warmup sweep ──────────────────────────────────────────
    for seed in range(n_seeds):
        trainer = QRLTrainer(config=config._replace(n_epochs=warmup_epochs),
                             target=target, seed=seed)
        for _ in range(warmup_epochs):
            trainer.train_step()
        result = trainer.evaluate(n_states=50)
        fid = result["avg_fidelity"]
        print(f"  Seed {seed:2d}: warmup fidelity = {fid:.4f}")
        if fid > best_fidelity:
            best_fidelity = fid
            best_seed = seed
            best_params = trainer.params

    print(f"\n  ★ Best seed: {best_seed} (fidelity={best_fidelity:.4f}) — continuing full training...\n")

    # ── Phase 2: Full training from best seed ─────────────────────────
    remaining = max(n_epochs - warmup_epochs, 100)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    trainer_full, eval_result = train(
        delay_ns=delay_ns,
        n_epochs=remaining,
        dla_guided=True,
        seed=best_seed,
        log_dir=log_dir,
        run_suffix=timestamp,
    )
    return trainer_full, eval_result


# ═══════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MQC QRL Training")
    parser.add_argument(
        "--delay", type=float, nargs="+", default=[2.0],
        help="Communication delay(s) in ns",
    )
    parser.add_argument("--n_epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_dir", type=str, default="results")
    parser.add_argument("--no_dla", action="store_true", help="Disable DLA guidance")
    parser.add_argument("--compare", action="store_true",
                        help="Compare DLA-guided vs unconstrained")
    parser.add_argument("--n_seeds", type=int, default=0,
                        help="Run multi-seed warmup (0=disabled). E.g. --n_seeds 8")
    parser.add_argument("--warmup_epochs", type=int, default=30,
                        help="Warmup epochs per seed (used with --n_seeds)")
    args = parser.parse_args()

    if args.n_seeds > 0:
        print(f"\n[Multi-seed mode] n_seeds={args.n_seeds}, warmup={args.warmup_epochs} epochs each")
        for delay in args.delay:
            multi_seed_train(
                delay_ns=delay,
                n_epochs=args.n_epochs or 300,
                n_seeds=args.n_seeds,
                warmup_epochs=args.warmup_epochs,
                log_dir=args.log_dir,
            )
    elif args.compare:
        for delay in args.delay:
            compare_dla_vs_random(
                delay_ns=delay,
                n_epochs=args.n_epochs or 200,
                seed=args.seed,
            )
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        for delay in args.delay:
            train(
                delay_ns=delay,
                n_epochs=args.n_epochs,
                dla_guided=not args.no_dla,
                seed=args.seed,
                log_dir=args.log_dir,
                run_suffix=timestamp
            )

