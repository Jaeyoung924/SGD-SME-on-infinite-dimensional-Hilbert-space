import numpy as np
import yaml
import matplotlib.pyplot as plt
import os
import sys
from tqdm import tqdm
import torch
import ctypes
import scipy.linalg

# ==============================================================================
# 1. System & Utils Setup
# ==============================================================================
class WindowsInhibitor:
    def inhibit(self):
        try: ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        except: pass
    def uninhibit(self):
        try: ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        except: pass

try:
    from utils import get_h_matrix, get_q_vector
except ImportError:
    print("❌ Error: utils.py가 필요합니다.")
    sys.exit(1)

# ==============================================================================
# 2. Analytic Solution (Standard SDE Scaling: Fixed Diffusion)
# ==============================================================================
def get_analytic_continuous_sme_moment(H_np, q_vector, actual_T, c_init_np):
    """
    Standard SDE: dX = -HX dt + Sigma dW
    여기서 Sigma는 eta와 무관한 상수 행렬이어야 합니다.
    """
    D = H_np.shape[0]
    
    # 1. Eigen-decomposition
    evals, evecs = np.linalg.eigh(H_np)
    
    # 2. Mean Evolution
    y_init = evecs.T @ c_init_np
    mu_y = y_init * np.exp(-evals * actual_T)
    
    # 3. Covariance Evolution
    # [핵심 수정] eta에 의존하지 않는 고정된 Diffusion Rate를 정의합니다.
    # Simulation에서 noise = sqrt(eta) * M 을 쓸 것이므로,
    # Variance per step = eta * (M.T @ M)
    # Continuous Rate = Variance / eta = M.T @ M (상수!)
    
    # M = diag(sqrt_q) @ H.T
    raw_noise_mat = (np.diag(np.sqrt(q_vector)) @ H_np.T)
    
    # D_cont = M.T @ M (Constant Diffusion Matrix)
    D_cont_rate = raw_noise_mat.T @ raw_noise_mat
    
    # Transform to eigenbasis
    D_y = evecs.T @ D_cont_rate @ evecs
    
    # Solve Lyapunov
    Sigma_y = np.zeros((D, D))
    for i in range(D):
        for j in range(D):
            denom = evals[i] + evals[j]
            if abs(denom) < 1e-9:
                Sigma_y[i, j] = D_y[i, j] * actual_T
            else:
                Sigma_y[i, j] = (D_y[i, j] / denom) * (1 - np.exp(-denom * actual_T))
                
    # Back to original basis
    mu_x = evecs @ mu_y
    Sigma_x = evecs @ Sigma_y @ evecs.T
    
    # 4th Moment Calculation
    tr_Sigma = np.trace(Sigma_x)
    norm_mu_sq = np.sum(mu_x**2)
    tr_Sigma_sq = np.trace(Sigma_x @ Sigma_x)
    mu_Sigma_mu = mu_x.T @ Sigma_x @ mu_x
    
    expected_fourth_moment = (tr_Sigma + norm_mu_sq)**2 + 2*tr_Sigma_sq + 4*mu_Sigma_mu
    
    return expected_fourth_moment

# ==============================================================================
# 3. SGD Simulation Loop (sqrt(eta) Scaling)
# ==============================================================================
@torch.jit.script
def fast_sgd_simulation_loop(c: torch.Tensor, 
                             step_matrix: torch.Tensor, 
                             noise_coef_matrix: torch.Tensor, 
                             n_iter: int, 
                             chunk_size: int,
                             noise_type: str):
    xi_buffer = torch.empty((chunk_size, c.shape[1]), dtype=c.dtype, device=c.device)
    
    for _ in range(n_iter):
        if noise_type == 'rademacher': 
            xi_buffer.random_(0, 2)
            xi_buffer.mul_(2.0).sub_(1.0)
         
        elif noise_type == 'asymmetric':
            # u는 0~1 사이의 균등 분포 난수
            u = torch.rand((chunk_size, c.shape[1]), dtype=c.dtype, device=c.device)
            
            # [수정됨] numpy 대신 상수값(또는 파이썬 기본 연산) 직접 입력
            # val_high = 1.41421356237 # sqrt(2)
            # val_low = -0.70710678118 # -sqrt(0.5)
            
            # xi_buffer = torch.where(u > 2/3, 
            #                         torch.tensor(val_high, dtype=c.dtype, device=c.device), 
            #                         torch.tensor(val_low, dtype=c.dtype, device=c.device))

            # [수정됨] 80%는 -0.5, 20%는 2.0이 되도록 설정
            val_high = 2.0 
            val_low = -0.5 

            # u는 0~1 사이의 균등분포이므로 상위 20%는 u > 0.8 (또는 4/5)
            xi_buffer = torch.where(u > 0.8, 
                                    torch.tensor(val_high, dtype=c.dtype, device=c.device), 
                                    torch.tensor(val_low, dtype=c.dtype, device=c.device))
            
        elif noise_type == 'gaussian':
            xi_buffer.normal_(0.0, 1.0)
        else:
            xi_buffer.normal_(0.0, 1.0)

        # Update
        c = torch.mm(c, step_matrix)
        c.addmm_(xi_buffer, noise_coef_matrix)
        
    return c

# ==============================================================================
# 4. Experiment Runner
# ==============================================================================
def run_experiment(config_file='config.yaml'):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, config_file)
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    sim_conf = config['simulation']
    dims = sim_conf['dimension_D']
    T = sim_conf['terminal_time_T']
    
    # Standard SDE는 분산이 큽니다. Trials를 충분히 늘려주세요.
    trials = sim_conf.get('trials', 100000)
    noise_type = sim_conf['noise_type']
    batch_size = sim_conf.get('batch_size', 50000)
    
    step_sizes = np.logspace(-2, -1.0, 8)
    
    dtype = torch.float64
    all_results = {}

    inhibitor = WindowsInhibitor()
    inhibitor.inhibit()
    torch.set_num_threads(os.cpu_count())

    print(f"🚀 Experiment: SGD vs Continuous SME (Standard Euler-Maruyama)")
    print(f"   Noise Scaling: sqrt(eta) -> Fixed Diffusion SDE")

    for D in dims:
        print(f"\n[Dimension D={D}] Processing...")
        H_np = get_h_matrix(config['h_matrix'], D)
        q_np = get_q_vector(sim_conf['q_decay_rate'], D)
        
        # np.random.seed(9)
        # c_init_base = np.random.randn(D) * 0.1
        c_init_base = np.zeros(D)
        
        H = torch.tensor(H_np, dtype=dtype)
        sqrt_q = torch.tensor(np.sqrt(q_np), dtype=dtype)
        c_init_vec = torch.tensor(c_init_base, dtype=dtype)
        I = torch.eye(D, dtype=dtype)
        
        errors = []
        mcses = []

        for eta in tqdm(step_sizes, desc=f"Eta Sweep"):
            N_iter = int(T / eta)
            actual_T = N_iter * eta 
            
            # 1. Analytic Solution (eta 독립적)
            analytic_val = get_analytic_continuous_sme_moment(H_np, q_np, actual_T, c_init_base)
            
            # 2. Simulation Setup
            step_mat = (I - eta * H).T
            
            # [핵심] Standard SDE Scaling: eta 대신 sqrt(eta) 사용
            # noise_mat = sqrt(eta) * (diag(sqrt_q) @ H.T)
            # Transpose 제거 (Numpy 코드와 물리적 일치)
            noise_mat = (np.sqrt(eta) * (torch.diag(sqrt_q) @ H.T))
            
            num_batches = int(np.ceil(trials / batch_size))
            sum_val_4th = 0.0
            sq_sum_val_4th = 0.0
            
            with torch.no_grad():
                for b in range(num_batches):
                    cur_sz = min(batch_size, trials - b * batch_size)
                    c_sgd = c_init_vec.repeat(cur_sz, 1)
                    
                    c_result = fast_sgd_simulation_loop(
                        c_sgd, step_mat, noise_mat, N_iter, cur_sz, noise_type
                    )
                    
                    norm_sq = (c_result**2).sum(dim=1)
                    val_4th = norm_sq**2
                    
                    sum_val_4th += val_4th.sum().item()
                    sq_sum_val_4th += (val_4th**2).sum().item()
            
            mean_sgd = sum_val_4th / trials
            var_sgd = (sq_sum_val_4th / trials) - (mean_sgd**2)
            
            # 3. Absolute Error (상대오차 X)
            weak_error = abs(mean_sgd - analytic_val)
            mcse = np.sqrt(var_sgd / trials)
            
            errors.append(weak_error)
            mcses.append(mcse)
            
        all_results[D] = (np.array(errors), np.array(mcses))

    plot_results(step_sizes, all_results)
    inhibitor.uninhibit()

# ==============================================================================
# 5. Plotting Function
# ==============================================================================
def plot_results(step_sizes, results_dict):
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    markers = ['o', 's', '^', 'D', 'v']
    
    for idx, (D, (errs, mcses)) in enumerate(results_dict.items()):
        c = colors[idx % len(colors)]
        m = markers[idx % len(markers)]
        
        # norm = D**2  <-- 이 줄은 아예 삭제하시거나 주석 처리하시면 됩니다.
        
        # errs와 mcses를 나누지 않고 그대로 사용합니다!
        ax.errorbar(step_sizes, errs, yerr=mcses,
                    label=f'Dimension D={D}',
                    fmt=f'-{m}', color=c, ecolor=c,
                    elinewidth=2, capsize=5,
                    markeredgecolor='k', markeredgewidth=1.0, markersize=9,
                    alpha=0.9, zorder=2)

    last_D = list(results_dict.keys())[-1]
    ref_x = step_sizes
    
    # 여기서도 / (last_D**2) 부분을 제거하여 원래의 스케일 기준점을 잡습니다.
    base_y = results_dict[last_D][0][-1]
    
    # for idx, (D, (errs, mcses)) in enumerate(results_dict.items()):
    #     c = colors[idx % len(colors)]
    #     m = markers[idx % len(markers)]
        
    #     norm = D**2
        
    #     ax.errorbar(step_sizes, errs / norm, yerr=mcses / norm,
    #                 label=f'Dimension D={D}',
    #                 fmt=f'-{m}', color=c, ecolor=c,
    #                 elinewidth=2, capsize=5,
    #                 markeredgecolor='k', markeredgewidth=1.0, markersize=9,
    #                 alpha=0.9, zorder=2)

    # last_D = list(results_dict.keys())[-1]
    # ref_x = step_sizes
    # base_y = results_dict[last_D][0][-1] / (last_D**2)
    
    # Order 1 Reference Line
    ax.loglog(ref_x, base_y * (ref_x / ref_x[-1])**1.0, 
              'k:', linewidth=2, alpha=0.8, 
              label=r'Ref $O(\eta)$')

    # ax.set_xlabel(r'Step Size ($\eta$)', fontsize=14)
    # ax.set_ylabel(r'Weak Error (Normalized by $D^2$)', fontsize=14)
    # ax.set_title(r'Weak Convergence (Standard SDE Limit)', fontsize=16)
    
    ax.grid(True, which="both", ls="-", alpha=0.2)
    ax.legend(loc='upper left', fontsize=15, framealpha=0.9)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_experiment()