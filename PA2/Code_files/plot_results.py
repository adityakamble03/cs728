import numpy as np
import matplotlib.pyplot as plt
import os

runs = [
    ("A1_mem_rnn_tanh_noclip",   "A1: RNN tanh no-clip (mem)",   False),
    ("A2_mem_rnn_tanh_clip005",  "A2: RNN tanh clip=0.05 (mem)", False),
    ("A3_mem_rnn_tanh_clip001",  "A3: RNN tanh clip=0.01 (mem)", False),
    ("A4_mem_gru_noclip",        "A4: GRU no-clip (mem)",        True),
    ("A5_mem_gru_clip005",       "A5: GRU clip=0.05 (mem)",      True),
    ("B1_mul_rnn_tanh_noclip",   "B1: RNN tanh no-clip (mul)",   False),
    ("B2_mul_gru_noclip",        "B2: GRU no-clip (mul)",        True),
]

os.makedirs("plots", exist_ok=True)

for name, title, has_gates in runs:
    path = f"{name}_final_state.npz"
    if not os.path.exists(path):
        print(f"Skipping {path} (not found)")
        continue

    z = np.load(path, allow_pickle=True)
    is_mem = name.startswith("A")  # A1-A5 are mem task

    # ------------------------------------------------------------------ #
    # Load arrays
    # ------------------------------------------------------------------ #
    train_nll     = z["train_nll"]        # (maxiters,)  per-iteration
    valid_err     = z["valid_error"]      # (num_checkpoints,)
    grad_norm     = z["gradient_norm"]    # (maxiters,)  per-iteration
    grad_time     = z["grad_time"]        # (num_checkpoints, Tstore)  NaN-padded
    rho           = z["rho_Whh"]          # (num_checkpoints,)

    # ------------------------------------------------------------------ #
    # Plot 1 (main): For A1-A5 replace valid error with train NLL.
    #                For B1-B2 keep valid error (regression task).
    # ------------------------------------------------------------------ #
    # last non-nan checkpoint for grad_time and sat_time
    g = grad_time[-1]
    g = g[np.isfinite(g)]

    sat_time = z["sat_time"]
    s = sat_time[-1]
    s = s[np.isfinite(s)]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(title)

    # left: log10 gradient-through-time histogram (unchanged for all runs)
    axes[0].hist(np.log10(g + 1e-12), bins=60)
    axes[0].set_title("log10 ||dL/dh_t||")
    axes[0].set_xlabel("log10 gradient norm")
    axes[0].set_ylabel("count")

    # center: saturation distance histogram (unchanged)
    axes[1].hist(s, bins=60, range=(0, 1))
    axes[1].set_title("Hidden saturation distance")
    axes[1].set_xlabel("distance to saturation")
    axes[1].set_ylabel("count")

    # right: train NLL for mem runs (A1-A5), valid error for regression runs (B1-B2)
    if is_mem:
        tnll = train_nll[train_nll >= 0]   # strip uninitialised -1 entries
        axes[2].plot(tnll)
        axes[2].set_title("Training NLL")
        axes[2].set_xlabel("iteration")
        axes[2].set_ylabel("NLL")
    else:
        ve = valid_err[valid_err >= 0]
        axes[2].plot(ve)
        axes[2].set_title("Validation error (%)")
        axes[2].set_xlabel("checkpoint")
        axes[2].set_ylabel("error %")

    plt.tight_layout()
    plt.savefig(f"plots/{name}_main.png", dpi=150)
    plt.close()

    # ------------------------------------------------------------------ #
    # Plot 2: rho(W_hh) over checkpoints  (unchanged)
    # ------------------------------------------------------------------ #
    fig2, ax = plt.subplots(figsize=(6, 4))
    rho_valid = rho[rho >= 0]
    ax.plot(rho_valid)
    ax.set_title(f"{title} — rho(W_hh)")
    ax.set_xlabel("checkpoint")
    ax.set_ylabel("spectral radius")
    plt.tight_layout()
    plt.savefig(f"plots/{name}_rho.png", dpi=150)
    plt.close()

    # ------------------------------------------------------------------ #
    # Plot 3 (NEW): Gradient norm over training iterations
    # ------------------------------------------------------------------ #
    fig3, ax = plt.subplots(figsize=(8, 4))
    gn = grad_norm[grad_norm >= 0]        # strip uninitialised -1 entries
    iters = np.where(grad_norm >= 0)[0]   # actual iteration indices

    ax.plot(iters, gn, linewidth=0.6, alpha=0.7, label="grad norm (raw)")

    # smooth with a simple moving average for readability
    window = max(1, len(gn) // 100)
    if len(gn) >= window:
        smoothed = np.convolve(gn, np.ones(window) / window, mode="valid")
        ax.plot(iters[window - 1:], smoothed, linewidth=1.5,
                color="red", label=f"moving avg (w={window})")

    ax.set_title(f"{title} — Gradient norm over training")
    ax.set_xlabel("iteration")
    ax.set_ylabel("gradient norm")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"plots/{name}_gradnorm.png", dpi=150)
    plt.close()

    # ------------------------------------------------------------------ #
    # Plot 4 (NEW): Gradient-through-time histogram at multiple checkpoints
    # ------------------------------------------------------------------ #
    # Pick up to 4 evenly spaced checkpoints that have valid data
    n_ckpts = grad_time.shape[0]
    candidate_idxs = np.linspace(0, n_ckpts - 1, 6, dtype=int)
    valid_idxs = [i for i in candidate_idxs
                  if np.any(np.isfinite(grad_time[i]))][:4]

    n_panels = len(valid_idxs)
    if n_panels == 0:
        print(f"  No valid grad_time checkpoints for {name}, skipping histogram.")
    else:
        fig4, axes4 = plt.subplots(1, n_panels, figsize=(5 * n_panels, 4),
                                   sharey=False)
        if n_panels == 1:
            axes4 = [axes4]
        fig4.suptitle(f"{title} — Gradient-through-time histogram at checkpoints")

        for ax4, idx in zip(axes4, valid_idxs):
            g_ckpt = grad_time[idx]
            g_ckpt = g_ckpt[np.isfinite(g_ckpt)]
            ax4.hist(np.log10(g_ckpt + 1e-12), bins=40, color="steelblue",
                     edgecolor="none")
            ax4.set_title(f"checkpoint {idx}")
            ax4.set_xlabel("log10 ||dL/dh_t||")
            ax4.set_ylabel("count")

        plt.tight_layout()
        plt.savefig(f"plots/{name}_gradtime_hist.png", dpi=150)
        plt.close()

    # ------------------------------------------------------------------ #
    # Plot 5: Gate saturation (GRU only, unchanged)
    # ------------------------------------------------------------------ #
    if has_gates and "gate_z_sat_time" in z.files:
        zs = z["gate_z_sat_time"][-1]
        rs = z["gate_r_sat_time"][-1]
        zs = zs[np.isfinite(zs)]
        rs = rs[np.isfinite(rs)]
        if len(zs) > 0 and len(rs) > 0:
            fig5, axes5 = plt.subplots(1, 2, figsize=(10, 4))
            fig5.suptitle(f"{title} — Gate saturation distances")
            axes5[0].hist(zs, bins=60, range=(0, 0.5))
            axes5[0].set_title("Update gate z")
            axes5[1].hist(rs, bins=60, range=(0, 0.5))
            axes5[1].set_title("Reset gate r")
            for ax5 in axes5:
                ax5.set_xlabel("distance to saturation")
                ax5.set_ylabel("count")
            plt.tight_layout()
            plt.savefig(f"plots/{name}_gates.png", dpi=150)
            plt.close()

    print(f"Saved plots for {name}")

print("All plots saved to ./plots/")