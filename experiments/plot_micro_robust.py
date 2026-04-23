"""
Publication-quality plots for Micro-Robust vs Standard GRAPE comparison.

Input CSVs (produced by micro_robust_comparison.py):
    results/micro_robust_comparison_*.csv
    results/micro_robust_training_log_*.csv
    results/ideal_pulse_waveform.csv
    results/std_pulse_waveform.csv
    results/robust_pulse_waveform.csv

Output PNGs saved in results/plots/:
    fig1_robustness_profile.png   -- fidelity vs jitter (main result)
    fig2_training_curves.png      -- convergence comparison (Val vs Cost)
    fig3_pulse_comparison.png     -- Ideal vs Standard vs Robust pulse shape
    fig4_composite_convergence.png-- composite pulse convergence overlay
    fig5_detail_*.png             -- Microwave distortion timeline vs Ideal (All scenarios)
"""

import argparse, csv, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ── Style ────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "figure.dpi": 200,
    "axes.grid": True,
    "grid.alpha": 0.3,
})

IDEAL_COLOR = "#7F7F7F" # Gray - Original/Ideal
STD_COLOR   = "#E07B54" # Orange - Standard
ROB_COLOR   = "#4A90D9" # Blue - Robust

def smooth(arr, w=5):
    arr = np.array(arr)
    # Use edge padding instead of zero padding to prevent edge drops
    padded = np.pad(arr, (w//2, w-1-w//2), mode='edge')
    return np.convolve(padded, np.ones(w)/w, mode='valid')

def load_robustness_csv(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append({k: float(v) for k, v in row.items()})
    return rows

def load_training_csv(path):
    std_e, std_f, std_v = [], [], []
    rob_e, rob_f, rob_v = [], [], []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            e = int(row["epoch"])
            fid, v_fid = float(row["fidelity"]), float(row["val_fidelity"])
            if row["method"].startswith("Standard"):
                std_e.append(e); std_f.append(fid); std_v.append(v_fid)
            else:
                rob_e.append(e); rob_f.append(fid); rob_v.append(v_fid)
    return {"std": (std_e, std_f, std_v), "rob": (rob_e, rob_f, rob_v)}

def load_pulse_csv(path):
    if not Path(path).exists(): return None, None
    rows = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows, reader.fieldnames

def plot_robustness_profile(rows, save_path, nominal_tau=2.0):
    taus = [r["eval_delay_ns"] for r in rows]
    std  = [r["std_avg_fidelity"] for r in rows]
    rob  = [r["rob_avg_fidelity"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(taus, std, "o-", color=STD_COLOR, lw=2, label="Standard GRAPE")
    ax.plot(taus, rob, "s-", color=ROB_COLOR, lw=2, label="Robust GRAPE (ours)")
    ax.axvline(nominal_tau, color="black", ls=":", alpha=0.5)
    ax.set_xlabel("Delay τ (ns)"); ax.set_ylabel("Fidelity")
    ax.set_title("Robustness Profile under Micro-Jitter (±0.04ns)")
    ax.legend(); plt.tight_layout()
    plt.savefig(save_path); plt.close()

def plot_training_curves(train_data, save_path):
    std_e, std_f, std_v = train_data["std"]
    rob_e, rob_f, rob_v = train_data["rob"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(std_e, smooth(std_v), color=STD_COLOR, lw=2, label="Standard (Window Avg)")
    ax.plot(rob_e, smooth(rob_v), color=ROB_COLOR, lw=2, label="Robust (Window Avg)")
    ax.plot(std_e, smooth(std_f), color=STD_COLOR, lw=1, ls="--", alpha=0.3)
    ax.plot(rob_e, smooth(rob_f), color=ROB_COLOR, lw=1, ls="--", alpha=0.3)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Fidelity")
    ax.set_title("Training Convergence: Cost vs Window Average")
    ax.legend(); plt.tight_layout()
    plt.savefig(save_path); plt.close()

def plot_pulse_comparison(ideal, std, rob, save_path):
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    def get_col(rows, key): return np.array([float(r[key]) for r in rows])
    t = get_col(std, "time_ns")
    
    titles = ["Amplitude Ω(t) [GHz]", "Sent Phase φ_A(t) [rad]", "Realized Phase at Node B φ_B(t) [rad]"]
    keys   = ["ampl_A_GHz", "phase_A_rad", "phase_B_nominal_rad"]
    
    for i in range(3):
        if ideal:
            # For ideal tau=0, so phase_A == phase_B
            v_key = keys[i] if i < 2 else "phase_A_rad"
            axes[i].step(get_col(ideal, "time_ns"), get_col(ideal, v_key), 
                         color=IDEAL_COLOR, ls="--", alpha=0.7, label="Pure Target (Ideal τ=0)")
        axes[i].step(t, get_col(std, keys[i]), color=STD_COLOR, lw=2, label="Standard (τ=2.0ns)")
        axes[i].step(t, get_col(rob, keys[i]), color=ROB_COLOR, lw=2, label="Micro-Robust (ours)")
        axes[i].set_ylabel(titles[i])
        if i == 0: axes[i].legend(loc="upper right", fontsize=9, ncol=3)

    axes[2].set_xlabel("Time (ns)")
    plt.tight_layout(); plt.savefig(save_path); plt.close()

def plot_distortion_timeline(ideal, std, rob, save_path, jitter_col, tau_val, nominal_tau=2.0):
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    t = np.linspace(0, 45, 2000)
    
    def interp_v(samp_t, samp_v, query_t):
        idx = np.searchsorted(samp_t, query_t, side="right") - 1
        return np.array(samp_v)[np.clip(idx, 0, len(samp_v)-1)]

    # Reference Ideal Wave (tau=0)
    t_ideal = [float(r["time_ns"]) for r in ideal]
    a_ideal = [float(r["ampl_A_GHz"]) for r in ideal]
    p_ideal = [float(r["phase_A_rad"]) for r in ideal]
    wave_ref = interp_v(t_ideal, a_ideal, t) * np.cos(2*np.pi*4.88*t + interp_v(t_ideal, p_ideal, t))

    # 오차값 계산 (+0.04, -0.02 등)
    jitter_diff = tau_val - nominal_tau
    sign = "+" if jitter_diff > 0 else ""

    for i, (rows, label, color) in enumerate([(std, "Standard", STD_COLOR), (rob, "Robust", ROB_COLOR)]):
        samp_t = [float(r["time_ns"]) for r in rows]
        ampl   = [float(r["ampl_A_GHz"]) for r in rows]
        ph_nom = [float(r["phase_B_nominal_rad"]) for r in rows]
        
        # Plot ideal reference background
        axes[i].plot(t, wave_ref, color=IDEAL_COLOR, lw=0.8, ls="--", alpha=0.5, label="Pure Target (Ideal τ=0)")

        # Nominal wave at tau=2.0
        wave_nom = interp_v(samp_t, ampl, t) * np.cos(2*np.pi*4.88*t + interp_v(samp_t, ph_nom, t))
        axes[i].plot(t, wave_nom, color="black", lw=1.5, alpha=0.9, label=f"{label} (τ={nominal_tau:.2f}ns)")
        
        # Distorted wave with jitter
        if jitter_col in rows[0]:
            ph_jit = [float(r[jitter_col]) for r in rows]
            wave_jit = interp_v(samp_t, ampl, t) * np.cos(2*np.pi*4.88*t + interp_v(samp_t, ph_jit, t))
            axes[i].plot(t, wave_jit, color=color, lw=1.2, ls="--", alpha=0.9, label=f"{label} Distorted (τ={tau_val:.2f}ns)")
        
        axes[i].set_ylabel("Waveform (GHz)")
        axes[i].legend(loc="upper right", fontsize=9, ncol=3)
        axes[i].set_title(f"{label} Microwave Performance under {sign}{jitter_diff:.3f}ns Jitter")

    axes[1].set_xlabel("Time (ns)"); plt.tight_layout(); plt.savefig(save_path); plt.close()

def plot_composite_convergence(ideal, std, rob, save_path, nominal_tau=2.0):
    """
    Overlay ALL jitter scenarios in one plot to show the 'Composite Pulse' effect.
    Robustness is visible when scenarios cluster tightly at the receiver (Node B).
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    t = np.linspace(0, 45, 2500)
    
    def interp_v(samp_t, samp_v, query_t):
        idx = np.searchsorted(samp_t, query_t, side="right") - 1
        return np.array(samp_v)[np.clip(idx, 0, len(samp_v)-1)]

    # Ideal Target sine wave
    t_ideal = [float(r["time_ns"]) for r in ideal]
    a_ideal = [float(r["ampl_A_GHz"]) for r in ideal]
    p_ideal = [float(r["phase_A_rad"]) for r in ideal]
    wave_ref = interp_v(t_ideal, a_ideal, t) * np.cos(2*np.pi*4.88*t + interp_v(t_ideal, p_ideal, t))

    for i, (rows, label, color) in enumerate([(std, "Standard GRAPE", STD_COLOR), 
                                              (rob, "Micro-Robust GRAPE (Composite)", ROB_COLOR)]):
        ax = axes[i]
        samp_t = [float(r["time_ns"]) for r in rows]
        ampl   = [float(r["ampl_A_GHz"]) for r in rows]
        
        # Overlay Scenario Sine Waves
        jitter_cols = [c for c in rows[0].keys() if c.startswith("phase_B_tau_") and c.endswith("_rad")]
        
        # 1. Target (Ideal)
        ax.plot(t, wave_ref, color="#AAAAAA", lw=1.0, ls="-", alpha=0.4, label="Ideal Target (τ=0)")
        
        # 2. All Jitter Variants (Faint lines)
        for jc in jitter_cols:
            tau_val = float(jc.split("_")[3].replace("ns",""))
            ph_jit = [float(r[jc]) for r in rows]
            wave_jit = interp_v(samp_t, ampl, t) * np.cos(2*np.pi*4.88*t + interp_v(samp_t, ph_jit, t))
            alpha = 0.6 if abs(tau_val - nominal_tau) < 0.001 else 0.25
            lw = 1.2 if abs(tau_val - nominal_tau) < 0.001 else 0.8
            ax.plot(t, wave_jit, color=color, lw=lw, alpha=alpha)

        ax.set_ylabel("Microwave Ω·cos(Φ) [GHz]")
        ax.set_title(f"{label}: Convergence of 5 Jitter Scenarios [±0.04ns]")
        
        # Dummy lines for legend
        from matplotlib.lines import Line2D
        custom_lines = [Line2D([0], [0], color="#AAAAAA", lw=1, alpha=0.6),
                        Line2D([0], [0], color=color, lw=1.5, alpha=0.8),
                        Line2D([0], [0], color=color, lw=0.8, alpha=0.3)]
        ax.legend(custom_lines, ["Ideal Target", "Nominal Scenario", "Jittered Scenarios"], 
                  loc="upper right", fontsize=9)

    axes[1].set_xlabel("Time (ns)")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def main():
    results = Path("results"); plots = results / "plots"; plots.mkdir(exist_ok=True)
    def latest(pattern):
        cands = sorted(results.glob(pattern), key=lambda p: p.stat().st_mtime)
        return cands[-1] if cands else None

    rob_csv = latest("micro_robust_comparison_*.csv")
    train_csv = latest("micro_robust_training_log_*.csv")
    ideal_p, std_p, rob_p = results/"ideal_pulse_waveform.csv", results/"std_pulse_waveform.csv", results/"robust_pulse_waveform.csv"

    if rob_csv: plot_robustness_profile(load_robustness_csv(rob_csv), plots/"fig1_robustness_profile.png")
    
    i_rows, _ = load_pulse_csv(ideal_p)
    s_rows, _ = load_pulse_csv(std_p)
    r_rows, _ = load_pulse_csv(rob_p)
    
    if s_rows and r_rows and i_rows:
        if train_csv: 
            print("Generating Fig 2 (Training Curves - Composite Fidelity vs Epoch)")
            plot_training_curves(load_training_csv(train_csv), plots/"fig2_training_curves.png")
            
        print("Generating Fig 3 (Waveform Structure)")
        plot_pulse_comparison(i_rows, s_rows, r_rows, plots/"fig3_pulse_comparison.png")
        
        print("Generating Fig 4 (Composite Convergence Overlay)")
        plot_composite_convergence(i_rows, s_rows, r_rows, plots/"fig4_composite_convergence.png")
        
        print("Generating Scenario-wise Details (Sub-plots for Fig 5)")
        jitter_cols = [col for col in s_rows[0].keys() if col.startswith("phase_B_tau_") and col.endswith("_rad")]
        for jc in jitter_cols:
            tau_str = jc.split("_")[3].replace("ns", "")
            tau_val = float(tau_str)
            save_path = plots / f"fig5_detail_{tau_str}ns.png"
            plot_distortion_timeline(i_rows, s_rows, r_rows, save_path, jc, tau_val)

if __name__ == "__main__": main()
