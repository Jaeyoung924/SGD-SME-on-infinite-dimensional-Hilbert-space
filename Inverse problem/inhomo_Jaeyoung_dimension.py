import numpy as np
import matplotlib.pyplot as plt
import time
import torch
import matplotlib.ticker as ticker
import random

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_full_experiment_exact_grid(K_max, make_plot=False):
    # ==========================================
    # 1. 설정
    # ==========================================
    N_x = 10
    epsilon = 0.1
    T_final = 1

    BASE_SEED = 9

    etas = np.logspace(-1.5, -1, 8)
    etas = etas[4:]

    n_monte_carlo = 1_000_000
    chunk_size = 5000   # 메모리에 맞게 조절
    n_sets = 1

    print("Simulation Configuration:")
    print(f"  Grid: {N_x}x{N_x}, Modes: {K_max}^2")
    print(f"  Etas: {etas}")
    print(f"  MC Samples: {n_monte_carlo}, Chunk size: {chunk_size}, Sets: {n_sets}")
    print("-" * 50)

    # ==========================================
    # 2. 전처리
    # ==========================================
    set_seed(BASE_SEED)

    x_1d = np.linspace(0, 1, N_x)
    X1, X2 = np.meshgrid(x_1d, x_1d)
    grid_points = np.stack([X1.ravel(), X2.ravel()], axis=1)
    N_grid = grid_points.shape[0]

    k_range = np.arange(1, K_max + 1)
    K1, K2 = np.meshgrid(k_range, k_range)
    modes = np.stack([K1.ravel(), K2.ravel()], axis=1)
    M = modes.shape[0]

    lambda_k = np.pi**2 * (modes[:, 0]**2 + modes[:, 1]**2)
    weights = np.exp(-(epsilon**2 * lambda_k) / 2)

    sin1 = np.sin(np.pi * grid_points[:, 0:1] * modes[:, 0:1].T)
    sin2 = np.sin(np.pi * grid_points[:, 1:2] * modes[:, 1:2].T)
    E_matrix = 2 * sin1 * sin2
    E_weighted = E_matrix * weights[None, :]
    mat_E_weighted = E_weighted[:, :, None] * E_weighted[:, None, :]

    Gram_matrix = (E_weighted.T @ E_weighted) / N_grid

    # ==========================================
    # Target
    # ==========================================
    x1 = grid_points[:, 0]
    x2 = grid_points[:, 1]

    phi_bar_vals = (
        x1*(1-x1)*x2*(1-x2) * (
            1.00*np.exp(-35*((x1-0.2)**2 + (x2-0.8)**2))
            + 0.80*np.exp(-30*((x1-0.6)**2 + (x2-0.4)**2))
            + 0.65*np.exp(-28*((x1-0.3)**2 + (x2-0.2)**2))
        )
    )

    c_target = (E_matrix.T @ phi_bar_vals) / N_grid
    c_target = c_target.reshape(K_max, K_max).flatten()
    # c_bar = c_target / np.linalg.norm(c_target)
    c_bar = c_target

    final_means = []
    total_start_time = time.time()

    # ==========================================
    # 3. 메인 루프
    # ==========================================
    for i_eta, eta in enumerate(etas):
        n_steps = int(T_final / eta)
        print(f"\n[K={K_max}] Processing eta = {eta:.2e} ({i_eta+1}/{len(etas)}), Steps={n_steps}")

        set_diff_means = []

        for i_set in range(n_sets):
            step_start = time.time()

            total_sum_diff = 0.0
            total_count = 0

            n_chunks = (n_monte_carlo + chunk_size - 1) // chunk_size

            for chunk_idx in range(n_chunks):
                bsz = min(chunk_size, n_monte_carlo - chunk_idx * chunk_size)

                # --- 초기화 ---
                c_sgd = np.zeros((bsz, M), dtype=np.float64)
                c_sme = np.zeros((bsz, M), dtype=np.float64)

                # --- Time Integration ---
                for n in range(n_steps):
                    # A. SGD Update
                    idxs = np.random.randint(0, N_grid, size=bsz)
                    e_weighted_xn = E_weighted[idxs, :]

                    diff_sgd = c_sgd - c_bar[None, :]
                    S_n = np.einsum('bi,bi->b', diff_sgd, e_weighted_xn)
                    c_sgd -= eta * e_weighted_xn * S_n[:, None]

                    # B. SME Update
                    diff_sme = c_sme - c_bar[None, :]
                    drift_sme = diff_sme @ Gram_matrix

                    S1 = -drift_sme[:, :, None] * drift_sme[:, None, :]

                    B = np.matmul(diff_sme, E_weighted.T)   # shape (bsz, N_grid)
                    S2 = np.einsum('nx,xij->nij', B**2 / N_grid, mat_E_weighted)

                    Q = S1 + S2

                    # 수치 안정성
                    eps_aux = 1e-8
                    Q += eps_aux * np.eye(M)[None, :, :]

                    # batched cholesky
                    Q_torch = torch.from_numpy(Q).to(torch.float64)
                    L = torch.linalg.cholesky(Q_torch).numpy()

                    Z = np.random.randn(bsz, M)
                    sme_noise = np.einsum('bij,bj->bi', L, Z)

                    c_sme += eta * (-drift_sme + sme_noise)

                # --- 마지막 값만 누적 ---
                g_sgd = np.sum(c_sgd**2, axis=1)**2
                g_sme = np.sum(c_sme**2, axis=1)**2
                diff_vals = g_sgd - g_sme

                total_sum_diff += np.sum(diff_vals)
                total_count += bsz

            current_mean = total_sum_diff / total_count
            set_diff_means.append(current_mean)

            elapsed = time.time() - step_start
            print(f"  set {i_set+1}/{n_sets} finished in {elapsed:.1f}s")

        final_means.append(np.mean(set_diff_means))

    total_elapsed = time.time() - total_start_time
    print("\n" + "=" * 50)
    print(f"[K={K_max}] All simulations finished in {total_elapsed:.1f} seconds.")

    means = np.abs(np.array(final_means))

    if make_plot:
        plt.figure(figsize=(8, 6))
        plt.plot(etas, means, 'o-', label=f'K={K_max}')

        C = np.median(means / etas**2)
        ref_line = C * etas**2
        plt.plot(etas, ref_line, 'k--', label=r'Reference $O(\eta^2)$')

        plt.xscale('log')
        plt.yscale('log')

        ax = plt.gca()
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1e"))
        plt.tick_params(axis='y', which='major', labelsize=11)

        plt.grid(True, which="minor", ls=":", alpha=0.3)
        plt.grid(True, which="both", ls="-", alpha=0.5)
        plt.legend(fontsize=15)
        plt.show()

    return etas, means


# def run_dimension_sweep():
#     K_list = [2, 3, 4, 6, 8]
#     all_results = {}

#     plt.figure(figsize=(8, 6))
#     ref_done = False

#     for K_max in K_list:
#         etas, means = run_full_experiment_exact_grid(K_max, make_plot=False)
#         all_results[K_max] = {
#             "etas": etas,
#             "means": means
#         }

#         plt.plot(etas, means, 'o-', label=fr'$K={K_max}$')

#         if not ref_done:
#             C = np.median(means / etas**2)
#             ref_line = C * etas**2
#             plt.plot(etas, ref_line, 'k--', label=r'Reference $O(\eta^2)$')
#             ref_done = True

#     plt.xscale('log')
#     plt.yscale('log')

#     ax = plt.gca()
#     ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1e"))
#     plt.tick_params(axis='y', which='major', labelsize=11)

#     plt.grid(True, which="minor", ls=":", alpha=0.3)
#     plt.grid(True, which="both", ls="-", alpha=0.5)
#     plt.legend(fontsize=13)

#     plt.savefig('sgd_sme_convergence_dimension_sweep.png', dpi=200, bbox_inches='tight')
#     plt.show()

#     return all_results

def run_dimension_sweep():
    K_list = [2, 3, 4, 6, 8]
    all_results = {}

    plt.figure(figsize=(8, 6))

    for K_max in K_list:
        etas, means = run_full_experiment_exact_grid(K_max, make_plot=False)

        all_results[K_max] = {
            "etas": etas,
            "means": means
        }

        plt.plot(etas, means, 'o-', label=fr'$K={K_max}$')

    # ---------------------------------
    # reference line (마지막에 그림)
    # ---------------------------------
    ref_K = K_list[0]
    etas = all_results[ref_K]["etas"]
    means = all_results[ref_K]["means"]

    C = np.median(means / etas**2)
    ref_line = C * etas**2

    plt.plot(etas, ref_line, 'k--', label=r'Reference $O(\eta^2)$')

    plt.xscale('log')
    plt.yscale('log')

    ax = plt.gca()
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1e"))
    plt.tick_params(axis='y', which='major', labelsize=11)

    plt.grid(True, which="minor", ls=":", alpha=0.3)
    plt.grid(True, which="both", ls="-", alpha=0.5)
    plt.legend(fontsize=13)

    plt.savefig('sgd_sme_convergence_dimension_sweep.png', dpi=200, bbox_inches='tight')
    plt.show()

    # ---------------------------------
    # 데이터 저장
    # ---------------------------------
    np.savez(
        "sgd_sme_dimension_sweep_data.npz",
        **{f"K{K}": all_results[K]["means"] for K in K_list},
        etas=etas
    )

    return all_results


if __name__ == "__main__":
    results = run_dimension_sweep()