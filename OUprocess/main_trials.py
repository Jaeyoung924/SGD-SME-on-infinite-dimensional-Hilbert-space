import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
import os
from tqdm import tqdm
import torch
from scipy.linalg import eigh

# ==============================================================================
# 1. Analytic Solution
# ==============================================================================
def get_analytical_moments(H, q, c_init, eta, T):
    lambdas, V = eigh(H)
    c0_tilde = V.T @ c_init
    Q_mat = np.diag(q)
    S = eta * (H @ Q_mat @ H)
    S_tilde = V.T @ S @ V
    Li_plus_Lj = lambdas[:, None] + lambdas[None, :]
    exp_factor = np.exp(-Li_plus_Lj * T)
    Sigma_tilde = (S_tilde / Li_plus_Lj) * (1 - exp_factor)
    mu_tilde = c0_tilde * np.exp(-lambdas * T)
    return np.sum(mu_tilde**2) + np.trace(Sigma_tilde)

# ==============================================================================
# 2. Simulation Loop
# ==============================================================================
@torch.jit.script
def fast_simulation_loop(c: torch.Tensor,
                         step_matrix: torch.Tensor,
                         noise_coef_matrix: torch.Tensor,
                         n_iter: int,
                         chunk_size: int,
                         noise_type: str):

    xi_buffer = torch.empty((chunk_size, c.shape[1]), dtype=c.dtype, device=c.device)

    for _ in range(n_iter):

        if noise_type == 'rademacher':
            xi_buffer.random_(0, 2).mul_(2.0).sub_(1.0)

        elif noise_type == 'gaussian':
            xi_buffer.normal_(0.0, 1.0)

        else:
            xi_buffer.uniform_(-1.7320508, 1.7320508)

        c = torch.mm(c, step_matrix)
        c.addmm_(xi_buffer, noise_coef_matrix)

    return c


# ==============================================================================
# 3. Chunk Runner
# ==============================================================================
def run_simulation_chunk(n_samples, precomputed_matrices, simulation_params):

    (step_matrix, noise_coef_matrix, c_init_vec) = precomputed_matrices
    (T, eta, batch_size, noise_type) = simulation_params

    N_iter = int(T / eta)
    num_batches = int(np.ceil(n_samples / batch_size))

    partial_sum = 0.0
    partial_sq_sum = 0.0

    with torch.no_grad():

        for b in range(num_batches):

            current_sz = min(batch_size, n_samples - b * batch_size)

            c_batch = c_init_vec.repeat(current_sz, 1)

            c_final = fast_simulation_loop(
                c_batch,
                step_matrix,
                noise_coef_matrix,
                N_iter,
                current_sz,
                noise_type
            )

            g_vals = (c_final * c_final).sum(dim=1)

            partial_sum += g_vals.sum().item()
            partial_sq_sum += (g_vals ** 2).sum().item()

    return partial_sum, partial_sq_sum


# ==============================================================================
# 4. Main Experiment
# ==============================================================================
def run_cumulative_ensemble(FIXED_ETA, eta_tag):

    FIXED_D = 30
    T = 1.0
    BATCH_SIZE = 10000
    NOISE_TYPE = 'gaussian'
    N_REPEAT = 20

    trial_counts = np.logspace(2, 6, num=8, dtype=int)
    trial_counts = sorted(list(set(trial_counts)))

    H_np = np.diag(1.0 / np.arange(1, FIXED_D + 1)**0.5)
    q_np = np.ones(FIXED_D)
    sqrt_q_np = np.sqrt(q_np)

    np.random.seed(9)
    c_init_base = np.zeros(FIXED_D)

    print("\n======================================")
    print(f"Running experiment for eta = {FIXED_ETA}")
    print("======================================")

    exact_mean = get_analytical_moments(H_np, q_np, c_init_base, FIXED_ETA, T)

    device = torch.device("cpu")
    dtype = torch.float64

    H = torch.tensor(H_np, dtype=dtype, device=device)
    sqrt_q = torch.tensor(sqrt_q_np, dtype=dtype, device=device)

    c_init_vec = torch.tensor(c_init_base, dtype=dtype, device=device)

    I = torch.eye(FIXED_D, dtype=dtype, device=device)

    step_matrix = (I - FIXED_ETA * H).T
    noise_coef_matrix = (FIXED_ETA * (torch.diag(sqrt_q) @ H.T)).T

    precomputed = (step_matrix, noise_coef_matrix, c_init_vec)
    sim_params = (T, FIXED_ETA, BATCH_SIZE, NOISE_TYPE)

    all_means = np.zeros((N_REPEAT, len(trial_counts)))
    all_vars = np.zeros((N_REPEAT, len(trial_counts)))

    for r in range(N_REPEAT):

        iterator = tqdm(trial_counts, desc=f"Run {r+1}")

        torch.manual_seed(42 + r * 999)

        current_sum = 0.0
        current_sq_sum = 0.0
        current_N = 0

        for i, target_N in enumerate(iterator):

            delta_N = target_N - current_N

            if delta_N > 0:

                p_sum, p_sq = run_simulation_chunk(
                    delta_N,
                    precomputed,
                    sim_params
                )

                current_sum += p_sum
                current_sq_sum += p_sq
                current_N = target_N

            sim_mean = current_sum / current_N
            sim_mom2 = current_sq_sum / current_N

            in_run_var = sim_mom2 - (sim_mean ** 2)

            idx = trial_counts.index(target_N)

            all_means[r, idx] = np.abs(sim_mean - exact_mean)
            all_vars[r, idx] = in_run_var


    avg_weak_error = np.mean(all_means, axis=0)

    avg_in_run_variance = np.mean(all_vars, axis=0)

    variance_magnitude = np.sqrt(avg_in_run_variance / np.array(trial_counts))


    print("\n===== Summary =====")

    for N, err, var, mcse in zip(
            trial_counts,
            avg_weak_error,
            avg_in_run_variance,
            variance_magnitude):

        print(f"N={N:>8d} | weak_error={err:.6e} | variance={var:.6e} | MCSE={mcse:.6e}")


    save_dir = "saved_results"
    os.makedirs(save_dir, exist_ok=True)

    save_path = os.path.join(save_dir, f"trials_data_{eta_tag}.npz")

    np.savez(
        save_path,
        trial_counts=np.array(trial_counts),
        avg_weak_error=avg_weak_error,
        avg_in_run_variance=avg_in_run_variance,
        variance_magnitude=variance_magnitude,
        all_means=all_means,
        all_vars=all_vars,
        exact_mean=exact_mean,
        eta=FIXED_ETA
    )

    print(f"\nSaved data to: {save_path}")


    fig, ax = plt.subplots(figsize=(12,7))

    cmap = cm.get_cmap('turbo_r')

    ax.loglog(trial_counts, avg_weak_error, '#1f77b4', alpha=0.3)

    ax.scatter(trial_counts, avg_weak_error, color='#1f77b4', zorder=3)

    ref_y = avg_weak_error[0] * np.sqrt(trial_counts[0]) / np.sqrt(trial_counts)

    ax.loglog(trial_counts, ref_y, 'k--', alpha=0.5,
              label=r'Ref $O(1/\sqrt{N})$')

    ax.set_xlim(min(trial_counts)*0.9, max(trial_counts)*1.1)

    ax.grid(True, which="both", ls="-", alpha=0.2)

    ax.legend(fontsize=15)

    plt.tight_layout()

    fig_path = os.path.join(save_dir, f"figure_{eta_tag}.png")

    plt.savefig(fig_path, dpi=300, bbox_inches="tight")

    print(f"Saved figure to: {fig_path}")

    plt.close()


# ==============================================================================
# 5. Main
# ==============================================================================
if __name__ == "__main__":

    torch.set_num_threads(os.cpu_count())

    eta_list = [0.01, 0.02, 0.04]

    tag_list = ["eta001", "eta002", "eta004"]

    for eta, tag in zip(eta_list, tag_list):

        run_cumulative_ensemble(eta, tag)