import numpy as np
import yaml
import matplotlib.pyplot as plt
import os
from tqdm import tqdm
import torch
import time
import ctypes

# 윈도우 절전 모드 방지 클래스
class WindowsInhibitor:
    '''PC가 절전 모드로 들어가는 것을 막습니다.'''
    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001

    def inhibit(self):
        print("💤 Windows 절전 모드 진입을 차단합니다.")
        ctypes.windll.kernel32.SetThreadExecutionState(
            self.ES_CONTINUOUS | self.ES_SYSTEM_REQUIRED
        )

    def uninhibit(self):
        print("💤 Windows 절전 모드 차단을 해제합니다.")
        ctypes.windll.kernel32.SetThreadExecutionState(
            self.ES_CONTINUOUS
        )

# utils 함수들은 그대로 사용
from utils import (get_h_matrix, get_q_vector)

# ==========================================
# 0. JIT 컴파일된 고속 연산 루프
# ==========================================
@torch.jit.script
def fast_simulation_crn_loop(c_sgd: torch.Tensor, 
                             c_sme: torch.Tensor, 
                             step_matrix: torch.Tensor, 
                             noise_coef_matrix: torch.Tensor, 
                             N_iter: int):
    chunk_size = c_sgd.size(0)
    D = c_sgd.size(1)
    
    for _ in range(N_iter):
        # 1. Base Noise 생성 (Standard Normal)
        z = torch.randn((chunk_size, D), dtype=c_sgd.dtype, device=c_sgd.device)
        
        # 2. SME용 노이즈: 가우시안 그대로 사용
        xi_sme = z
        
        # 3. SGD용 노이즈: 부호 함수를 이용해 Rademacher 분포로 변환 (CRN:상관관계 최대화)
        # xi_sgd = torch.sign(z)
        
        # 3. SGD용 노이즈: 66.6% -sqrt{0.5}, 33.3% sqrt{2} (CRN:상관관계 최대화)
        # threshold = 0.4307
        # val_high = 1.41421356  # +sqrt(2)
        # val_low = -0.70710678  # -sqrt(0.5)
        
        # xi_sgd = torch.where(z > threshold, 
        #                      torch.tensor(val_high, dtype=z.dtype, device=z.device), 
        #                      torch.tensor(val_low, dtype=z.dtype, device=z.device))
        
        # 3. SGD용 노이즈: 80% -0.5, 20% 2 (평균 0, 분산 1 유지)
        threshold = 0.84162  # 표준정규분포에서 상위 20%를 가르는 임계값 (누적 확률 80%)
        val_high = 2.0       # 20% 확률로 나올 값
        val_low = -0.5       # 80% 확률로 나올 값 (-1/2)

        xi_sgd = torch.where(z > threshold, 
                            torch.tensor(val_high, dtype=z.dtype, device=z.device), 
                            torch.tensor(val_low, dtype=z.dtype, device=z.device))
        
        # 4. 업데이트 (행렬 곱으로 한 번에 처리하여 numpy 변환 없이 고속 연산)
        c_sgd = torch.mm(c_sgd, step_matrix) + torch.mm(xi_sgd, noise_coef_matrix)
        c_sme = torch.mm(c_sme, step_matrix) + torch.mm(xi_sme, noise_coef_matrix)

    return c_sgd, c_sme

# ==========================================
# 1. 배치 단위 시뮬레이션 (CPU 최적화 & CRN)
# ==========================================
def run_simulation_cpu_optimized(params):
    (eta, H_np, sqrt_q_np, c_init_base, T, 
     total_trials, batch_size, D) = params
    
    device = torch.device("cpu")
    dtype = torch.float64 
    
    H = torch.tensor(H_np, dtype=dtype, device=device)
    sqrt_q = torch.tensor(sqrt_q_np, dtype=dtype, device=device)
    c_init_vec = torch.tensor(c_init_base, dtype=dtype, device=device)
    I = torch.eye(D, dtype=dtype, device=device)
    
    step_matrix = (I - 2.0 * eta * H).T # transpose은 fast_simulation_crn_loop에서 눕히기 때문에
    noise_coef_matrix = 2.0 * eta * (H @ torch.diag(sqrt_q)).T # 마찬가지
    
    N_iter = int(T / eta)
    num_batches = int(np.ceil(total_trials / batch_size))
    
    total_diff_sum = 0.0
    total_diff_sq_sum = 0.0
    
    torch.manual_seed(42)
    
    with torch.no_grad():
        for b in range(num_batches):
            current_batch_size = min(batch_size, total_trials - b * batch_size)
            
            c_sgd = c_init_vec.repeat(current_batch_size, 1)
            c_sme = c_init_vec.repeat(current_batch_size, 1)
            
            # 단일 루프에서 SGD와 SME를 동시에 CRN으로 업데이트
            c_sgd, c_sme = fast_simulation_crn_loop(
                c_sgd, c_sme, step_matrix, noise_coef_matrix, N_iter
            )
            
            loss_sq_sgd = ((c_sgd * c_sgd).sum(dim=1)) ** 2
            loss_sq_sme = ((c_sme * c_sme).sum(dim=1)) ** 2
            
            # 두 결과의 '차이(diff)'를 직접 계산
            diff = loss_sq_sgd - loss_sq_sme
            
            total_diff_sum += diff.sum().item()
            total_diff_sq_sum += (diff ** 2).sum().item()
            
            del c_sgd, c_sme, diff
    
    mean_diff = (total_diff_sum / total_trials)# / (D**2)
    var_diff = ((total_diff_sq_sum / total_trials) - (mean_diff**2))# / (D**4)
    
    return mean_diff, var_diff

# ==========================================
# 2. 메인 실험 함수
# ==========================================
def run_experiment(config_file='config.yaml'):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(current_dir, config_file)
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    sim_conf = config['simulation']
    T = sim_conf['terminal_time_T']
    dimension_list = sim_conf['dimension_D']
    
    # [설정] CPU에서 10^7은 시간이 좀 걸리지만, 아래 방식으로 가장 빠릅니다.
    TARGET_TRIALS = sim_conf.get('trials', 1_000_000) 
    
    # [중요] CPU 최적 BATCH_SIZE
    # 너무 크면 L3 캐시 미스로 느려지고, 너무 작으면 루프 오버헤드 발생.
    # 20,000 ~ 50,000 정도가 CPU에서 적당합니다.
    BATCH_SIZE = 50_000 

    step_sizes = np.logspace(-1, -2, 8)
    all_dims_errors = {}

    print(f"--- CPU Optimized Simulation ---")
    print(f"Target Trials: {TARGET_TRIALS:,}")
    print(f"Batch Size: {BATCH_SIZE:,}")
    print(f"Parallelism: Using PyTorch internal OpenMP (All Cores)")

    all_dims_errors = {}
    
    for D in dimension_list:
        print(f"\n🔥 Running Experiment: Dimension D={D}")
        
        H = get_h_matrix(config['h_matrix'], D)
        q = get_q_vector(sim_conf['q_decay_rate'], D)
        sqrt_q = np.sqrt(q)
        
        c_init_base = np.zeros(D)

        err_list = []
        se_list = []  # Standard Error(표준 오차) 리스트 추가
        
        # Eta 루프
        for eta in tqdm(step_sizes, desc=f"D={D} Eta Sweep"):
            
            params = (eta, H, sqrt_q, c_init_base, T, 
                      TARGET_TRIALS, BATCH_SIZE, D)
            
            # 리턴값 받기 (평균 차이, 차이의 분산)
            mean_diff, var_diff = run_simulation_cpu_optimized(params)
            
            # Weak Error 계산 (절대값)
            weak_error = np.abs(mean_diff)
            err_list.append(weak_error)
            
            # Standard Error 계산
            # 두 독립 표본의 합산이 아니라, '차이(D)' 자체의 분산을 N으로 나눔
            se = np.sqrt(var_diff / TARGET_TRIALS)
            se_list.append(se)

        all_dims_errors[D] = (np.array(err_list), np.array(se_list))

    print(f"\n📊 Plotting Results...")
    plot_results_log(step_sizes, all_dims_errors)
    plot_results_regular(step_sizes, all_dims_errors)
    
    save_dir = "saved_results"
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "crn_weak_error_results.npz")
    save_results_npz(save_path, step_sizes, all_dims_errors)
    

def plot_results_log(step_sizes, results_dict):
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    markers = ['o', 's', '^', 'D', 'v']
    
    for idx, (D, (errs, mcses)) in enumerate(results_dict.items()):
        c = colors[idx % len(colors)]
        m = markers[idx % len(markers)]
        
        ax.plot(step_sizes, errs,
                label=f'Dimension D={D}',
                marker=m, linestyle='-', color=c,
                markeredgecolor='k', markeredgewidth=1.0, markersize=9,
                alpha=0.9, zorder=2)

    last_D = list(results_dict.keys())[-1]
    ref_x = step_sizes
    base_y = results_dict[last_D][0][-1] 
    
    # 2. Order 2 Reference Line으로 변경 (Figure 2(a) 기준)
    ax.loglog(ref_x, base_y * (ref_x / ref_x[-1])**2.0, 
              'k--', linewidth=2, alpha=0.8, 
              label=r'Ref $O(\eta^2)$')

    # 3. 명시적인 Log-Log 스케일 설정
    ax.set_xscale('log')
    ax.set_yscale('log')
    
    ax.grid(True, which="both", ls="-", alpha=0.2)
    ax.legend(loc='upper left', fontsize=15, framealpha=0.9)
    
    handles, labels = ax.get_legend_handles_labels()
    handles = handles[-2:] + handles[:-2]
    labels = labels[-2:] + labels[:-2]
    ax.legend(handles, labels, loc='upper left', fontsize=15, framealpha=0.9)
    
    ax.set_ylim()
    
    plt.tight_layout()
    # plt.show()

def plot_results_regular(step_sizes, results_dict):
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    markers = ['o', 's', '^', 'D', 'v']
    
    for idx, (D, (errs, mcses)) in enumerate(results_dict.items()):
        c = colors[idx % len(colors)]
        m = markers[idx % len(markers)]
        
        # 1. norm = D**2 제거 (논문은 정규화하지 않음)
        ax.errorbar(step_sizes, errs, yerr=mcses,
                    label=f'Dimension D={D}',
                    fmt=f'-{m}', color=c, ecolor=c,
                    elinewidth=2, capsize=5,
                    markeredgecolor='k', markeredgewidth=1.0, markersize=9,
                    alpha=0.9, zorder=2)

    last_D = list(results_dict.keys())[-1]
    ref_x = step_sizes
    base_y = results_dict[last_D][0][-1] 
    
    # 2. Reference Line 그리기 (ax.loglog 대신 ax.plot 사용)
    # ax.plot(ref_x, base_y * (ref_x / ref_x[-1])**2.0, 
    #           'k--', linewidth=2, alpha=0.8, 
    #           label=r'Ref $O(\eta^2)$')

    # 3. x축은 Log, y축은 Linear(일반 실수) 스케일 설정
    ax.set_xscale('log')
    ax.set_yscale('linear') # y축을 일반 스케일로 변경

    ax.grid(True, which="both", ls="-", alpha=0.2)
    ax.legend(loc='upper left', fontsize=15, framealpha=0.9)
    ax.set_ylim() # 필요하다면 범위 지정 가능
    
    plt.tight_layout()
    # plt.show()
    
def save_results_npz(save_path, step_sizes, results_dict):
    save_dict = {"step_sizes": np.array(step_sizes)}
    for D, (errs, mcses) in results_dict.items():
        save_dict[f"D{D}_errs"] = np.array(errs)
        save_dict[f"D{D}_mcses"] = np.array(mcses)
    np.savez(save_path, **save_dict)
    print(f"💾 Results saved to: {save_path}")
    
if __name__ == "__main__":
    start_time = time.time()
    
    # [중요] CPU 모든 코어를 연산 하나에 집중시킵니다.
    num_cores = os.cpu_count()
    torch.set_num_threads(num_cores)
    
    print("="*50)
    print(f"🚀 CPU Optimized Experiment Started (Threads: {num_cores})")
    print("="*50)
    
    try:
        run_experiment()
        
        end_time = time.time()
        elapsed = end_time - start_time
        m, s = divmod(elapsed, 60)
        print("\n" + "="*50)
        print(f"✅ Experiment Completed!")
        print(f"⏳ Total Time: {int(m)}m {s:.2f}s")
        print("="*50)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()