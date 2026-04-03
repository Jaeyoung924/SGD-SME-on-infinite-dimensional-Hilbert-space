from datetime import datetime
import yaml
import numpy as np
import os
import torch
from scipy.linalg import eigh
import matplotlib.pyplot as plt

# =========================================================
# 1. Config Loader (공통)
# =========================================================
def load_config(config_path='config.yaml'):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    full_path = os.path.join(base_dir, config_path)
    if not os.path.exists(full_path):
        raise FileNotFoundError(f"Config file not found at: {full_path}")
    with open(full_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

# =========================================================
# 2. Matrix Generator (Hybrid: main.py & analysis.py)
# =========================================================
def get_h_matrix(conf, dim):
    """
    [수정됨] 사용자 요청 구조 지원
    type: "diagonal_decay"
    params:
      decay_rate: 1.5
    -> Eigenvalues: 1 / k^(decay_rate)
    """
    # 1. 기본값 설정
    h_type = 'identity'
    params = {}

    # 2. 설정 파싱
    if isinstance(conf, dict):
        h_type = conf.get('type', 'identity')
        params = conf.get('params', {}) # params 키가 없으면 빈 딕셔너리
    elif isinstance(conf, str):
        h_type = conf

    # 3. 행렬 생성

    # Case B: Identity
    elif h_type == 'identity':
        return np.eye(dim)

    # Case C: AR(1) (혹시 몰라 유지)
    elif h_type == 'ar1':
        rho = params.get('rho', 0.5) if params else conf.get('rho', 0.5)
        indices = np.arange(dim) #[0,...,dim-1]
        dist_mat = np.abs(np.subtract.outer(indices, indices))
        return rho ** dist_mat
    
    # Case D: Tridiagonal
    elif h_type == 'tridiagonal':
        mat = np.eye(dim)
        mat += np.eye(dim, k=1) * 0.5
        mat += np.eye(dim, k=-1) * 0.5
        return mat

    # Fallback
    return np.eye(dim)

def get_q_vector(decay_power, dim):
    """
    q_vector_i = 1/i^(decay_power)
    """
    indices = np.arange(1, dim + 1)
    q_vector = 1 / (indices ** decay_power)
    return q_vector

# =========================================================
# 4. Noise Sampler
# =========================================================
def get_noise_xi_sampler(noise_type):
    """
    Args:
        noise_type (str): 'rademacher', 'centered_exponential', 'uniform' 중 하나

    Returns:
        function: (batch_size, dim) -> torch.Tensor
    """
    # 어떤 경우든 Var(noise)=1 맞춰줘야 한다. 그렇지 않으면 SME와 var차이 생김. 
    # 1. Rademacher Distribution (Values: -1 or 1)
    if noise_type == 'rademacher':
        # 0과 1을 뽑은 뒤, 2배 하고 1을 빼서 {-1, 1}로 변환
        return lambda m, d: torch.randint(0, 2, (m, d)).float() * 2 - 1

    # 2. Centered Exponential Distribution (Mean 0, Var 1)
    elif noise_type == 'centered_exponential':
        # Exp(1)은 Mean=1, Var=1.
        # 여기서 1을 빼면 Mean=0, Var=1이 됨.
        dist = torch.distributions.Exponential(1.0)
        return lambda m, d: dist.sample((m, d)) - 1.0

    # 3. Uniform Distribution on [-sqrt(3), sqrt(3)] (Mean 0, Var 1)
    elif noise_type == 'uniform':
        limit = np.sqrt(3) # 약 1.732
        # -limit ~ +limit 사이의 균등 분포
        return lambda m, d: torch.rand(m, d) * (2 * limit) - limit

    else:
        raise ValueError(f"지원하지 않는 noise_type입니다: {noise_type}")

# =========================================================
# 5. Simulation & Theory
# =========================================================
def run_simulation(dim, eta, steps, burn_in):
    # Analysis용 간이 시뮬레이션
    x = np.random.randn(dim)
    sq_norms = []
    for _ in range(burn_in):
        x = (1 - eta) * x - eta * np.random.randn(dim)
    for _ in range(steps):
        x = (1 - eta) * x - eta * np.random.randn(dim)
        sq_norms.append(np.sum(x**2))
    return np.mean(sq_norms)

def get_exact_loss_trajectory(t_array, H, q, c_exact_init, eta):
    """
    t_array: [t0, t1, ..., tn] 형태의 시간 배열
    H: D*D 행렬 (H_tilde)
    q: (D,) 사이즈의 Q 대각 성분 array
    c_exact_init: (D,) 사이즈의 초기 계수 array
    C: 노이즈 강도 상수
    """
    D = H.shape[0]
    
    # 1. H의 고유값 분해 (기저 변환을 위해 딱 한 번만 수행)
    L, V = eigh(H)  # L: (D,), V: (D, D)
    
    # 2. 초기값과 노이즈 행렬을 고유기저로 변환
    c0_tilde = V.T @ c_exact_init  # (D,)
    M0_tilde = np.outer(c0_tilde, c0_tilde)  # (D, D)
    
    Q_mat = np.diag(q)
    S = eta * (H @ Q_mat @ H)
    S_tilde = V.T @ S @ V  # (D, D)
    
    # 3. 모든 t에 대해 계산하기 위해 Li + Lj 행렬 미리 계산
    Li_plus_Lj = L[:, None] + L[None, :]  # (D, D)
    
    loss_trajectory = []
    
    for t in t_array:
        # 4. 시간 t에서의 공분산 행렬 (고유기저 상에서)
        exp_sum_t = np.exp(-Li_plus_Lj * t)
        
        # M_ij(t) = M0_ij * e^-(Li+Lj)t + (S_ij / (Li+Lj)) * (1 - e^-(Li+Lj)t)
        M_t_tilde = M0_tilde * exp_sum_t + (S_tilde / Li_plus_Lj) * (1 - exp_sum_t)
        
        # 5. Loss(t) = Tr(H * M(t)) = Tr(Lambda * M_t_tilde)
        # diag(L) @ M_t_tilde의 Trace는 sum(L_i * M_ii)
        loss_t = np.sum(L * np.diag(M_t_tilde))
        loss_trajectory.append(loss_t)
        
    return np.array(loss_trajectory)

def get_analytical_moments(H, q, c_init, eta, T):
    """
    SDE: d(phi) = -H phi dt + B dW_t 의 해 phi_T에 대해
    g(phi_T) = ||phi_T||^2 의 정확한 기댓값과 분산을 반환합니다.

    Parameters:
    - H: (D, D) 대칭 행렬 (Hessian)
    - q: (D,) 벡터 (Noise 공분산 Q의 대각 성분)
    - c_init: (D,) 초기값 벡터
    - eta: Step size (Noise scaling용)
    - T: Terminal time

    Returns:
    - mean_g: E[||phi_T||^2]
    - var_g: Var(||phi_T||^2)
    """
    D = H.shape[0]

    # 1. 고유값 분해 (Eigen-decomposition)
    # H = V @ diag(lambdas) @ V.T
    lambdas, V = eigh(H)  
    
    # 2. 고유 기저로 변환 (Basis Transformation)
    # 초기값 c0 -> c0_tilde
    c0_tilde = V.T @ c_init
    
    # Noise Matrix S = eta * H @ Q @ H
    # (사용자가 정의한 확산 계수 구조에 따름: B = eta * H @ sqrt(Q))
    # S_tilde = V.T @ S @ V
    Q_mat = np.diag(q)
    S = eta * (H @ Q_mat @ H)
    S_tilde = V.T @ S @ V

    # 3. 고유 기저 상에서의 공분산 행렬 Sigma_tilde 계산
    # Sigma_tilde_ij(T)를 구하기 위한 계수 행렬 (Li + Lj)
    Li_plus_Lj = lambdas[:, None] + lambdas[None, :]
    
    # Lyapunov 방정식의 해석적 해:
    # M_ij(T) = (S_tilde_ij / (Li + Lj)) * (1 - e^{-(Li+Lj)T})
    # (초기 공분산이 0이라고 가정. 만약 초기 분포가 있다면 항 추가 필요)
    exp_factor = np.exp(-Li_plus_Lj * T)
    Sigma_tilde = (S_tilde / Li_plus_Lj) * (1 - exp_factor)

    # 4. 평균 벡터 mu_tilde 계산 (Drift)
    # mu_tilde_i(T) = c0_tilde_i * e^{-lambda_i * T}
    mu_tilde = c0_tilde * np.exp(-lambdas * T)

    # 5. Expectation E[||phi_T||^2]
    # = ||mu||^2 + Tr(Sigma)
    # 기저 변환 후에도 Norm과 Trace는 보존됨 (Orthogonal Transform)
    norm_mu_sq = np.sum(mu_tilde**2)
    trace_sigma = np.trace(Sigma_tilde) # 혹은 np.sum(np.diag(Sigma_tilde))
    
    mean_g = norm_mu_sq + trace_sigma

    # 6. Variance Var(||phi_T||^2)
    # = 2*Tr(Sigma^2) + 4*mu.T @ Sigma @ mu
    # 모든 연산은 기저 변환된 _tilde 변수들로 수행해도 결과 동일
    trace_sigma_sq = np.sum(Sigma_tilde**2) # Element-wise 제곱의 합이 아님! 행렬 곱의 Trace임. 
    # 하지만 대칭행렬의 경우 Tr(A^2) = sum(A_ij^2)이므로 np.sum(Sigma_tilde**2)과 같음.
    
    mu_sigma_mu = mu_tilde @ Sigma_tilde @ mu_tilde
    
    var_g = 2 * trace_sigma_sq + 4 * mu_sigma_mu

    return mean_g, var_g

# =========================================================
# 6. Additional Theory Helpers (For analysis_eta.py)
# =========================================================


def get_sme_theoretical_variance(dim, eta):
    """ Analysis용: 단일 SME 값 """
    return (eta * dim) / 2.0

def get_sgd_theoretical_variance(dim, eta):
    """ Analysis용: 단일 SGD 값 """
    if eta >= 2.0:
        return float('inf')
    return (eta * dim) / (2.0 - eta)

def plot_results(sgd_loss, exact_loss, D, config):
    plt.figure(figsize=(10, 6))
    
    # 이론값 (검은 실선)
    plt.plot(exact_loss, 'k-', linewidth=2.5, label='SME (Discrete Theory)', alpha=0.6)
    
    # 시뮬레이션
    plt.plot(sgd_loss, 'b-', label='SGD (Simulation)', alpha=0.6, linewidth=1.5)
    # plt.plot(sme_loss, 'r--', label='SME (Simulation)', alpha=0.9, linewidth=1.5)
    
    plt.title(f"SGD vs SME Convergence Check\n(Dim={D}, $\eta$={config['simulation']['step_size']}, Trials={config['simulation']['num_trials']})")
    plt.xlabel("Iteration")
    plt.ylabel("Objective Function $\mathbb{E}[F(\phi)]$")
    plt.yscale('log')
    plt.legend()
    plt.grid(True, which="both", alpha=0.2)
    plt.tight_layout()
    
    file_name = f"h_{config['h_matrix']['type']}_D_{D}_xi_{config['simulation']['noise_type']}.png"
    plt.savefig(file_name, dpi=300, bbox_inches='tight')
    plt.show()

def plot_multi_eta(all_results, T, config):
    """이론값(실선)과 시뮬레이션(점선) 비교 그래프"""
    plt.figure(figsize=(10, 6))
    
    # 2. 각 Eta별 시뮬레이션 (점선)
    for eta, hist in all_results.items():
        time_axis = np.linspace(0, T, len(hist))
        plt.plot(time_axis, hist, '--', label=f"SGD $\eta$={eta}", alpha=0.8, zorder=2)
    
    plt.yscale('log')
    plt.xlabel("Time (t)")
    plt.ylabel("$\mathbb{E}[F(\phi)]$")
    plt.title(f"Convergence Check: Simulation vs Theory (T={T})")
    plt.legend()
    plt.grid(True, which="both", alpha=0.2)
    plt.tight_layout()
    
    file_name = f"traj_h_{config['h_matrix']['type']}_D_{config['simulation']['dimension_D']}_xi_{config['simulation']['noise_type']}.png"
    plt.savefig(file_name, dpi=300)
    plt.close()

def plot_error_analysis(step_sizes, error_list, config):
    """오차 수렴 차수 분석 (여러 차원 비교 및 O(eta^1.5) 반영)"""
    plt.figure(figsize=(10, 8))
    etas = np.array(step_sizes)
    
    # 1. 차원별 데이터 플롯 (error_list가 {D: errors} 형태의 딕셔너리인 경우)
    if isinstance(error_list, dict):
        print(f"\n[Convergence Analysis Result]")
        last_errors = None
        
        for D, errors in error_list.items():
            errors = np.array(errors)
            
            # 각 차원별 수렴 차수(Slope) 계산
            coeffs = np.polyfit(np.log(etas), np.log(errors), 1)
            empirical_slope = coeffs[0]
            
            # 각 차원별 데이터 플롯
            # plt.loglog(etas, errors, '-o', markersize=6, label=f'D={D} (Order: {empirical_slope:.2f})')
            plt.loglog(etas, errors, '-o', markersize=6, label=f'appoximated dimension={D}')
            
            # 터미널 출력
            print(f"Dimension D={D:3d} | Empirical Order: {empirical_slope:.4f}")
            last_errors = errors # 레퍼런스 라인 생성용 기준값 보관
            
        dim_label = "Comparison"
    else:
        # 기존처럼 단일 리스트가 들어온 경우 처리 (하위 호환)
        errors = np.array(error_list)
        coeffs = np.polyfit(np.log(etas), np.log(errors), 1)
        empirical_slope = coeffs[0]
        plt.loglog(etas, errors, 'ro-', markersize=8, label=f'D={config["simulation"]["dimension_D"]} (Order: {empirical_slope:.2f})')
        print(f"\n[Analysis Result]\nEmpirical Order: {empirical_slope:.4f}")
        last_errors = errors
        dim_label = config['simulation']['dimension_D']

    # 2. Reference Line (O(eta^1.5)) 추가
    # 가장 마지막에 그려진 데이터의 첫 지점을 기준으로 기준선 생성
    # ref_order = 2
    # reference_line = (etas ** ref_order) * (last_errors[0] / (etas[0] ** ref_order))
    # plt.loglog(etas, reference_line, 'k--', alpha=0.6, label=f'Reference ($O(\eta^{{{ref_order}}}))$')
    
    # --- 추가 O(eta^1) 라인 ---
    ref_order_1 = 1
    reference_line_1 = (etas ** ref_order_1) * (last_errors[0] / (etas[0] ** ref_order_1))
    plt.loglog(etas, reference_line_1, 'b:', alpha=0.6, label=f'Reference ($O(\eta^{{{ref_order_1}}}))$')

    # 3. 그래프 꾸미기
    plt.xlabel("Step size ($\eta$)", fontsize=12)
    plt.ylabel(r"Error: $|\mathbb{E}[g(\phi_{T/\eta})] - \mathbb{E}[g(\hat\varphi_{T/\eta})]|$", fontsize=12)
    plt.title(f"Convergence Order Check", fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    
    # 파일명 설정 (다중 차원인 경우 'multi' 표시)
    h_type = config['h_matrix']['type']
    now = datetime.now()
    timestamp = now.strftime("%Y%m%d_%H%M%S")
    trial_nbr = config['simulation'].get('trials', 'unknown')
    file_name = f"{timestamp}_{trial_nbr}_error_order_h_{h_type}_D_{dim_label}.png"
    
    plt.savefig(file_name, dpi=300)
    print(f"✅ Comparison plot saved as: {file_name}")
    plt.close()
    
# 

def get_discrete_sme_expectation(H, q, c_init, eta, T):
    D = len(c_init)
    N_iter = int(T / eta)
    Q = np.diag(q)
    
    # 초기 공분산 (phi_0는 확정적)
    P = np.outer(c_init, c_init)
    
    # M = I - eta * H
    M = np.eye(D) - eta * H
    # Noise = eta^2 * H * Q * H
    Noise = (eta**2) * (H @ Q @ H)
    
    final_loss = []
    # 지그재그 방지를 위해 SGD의 결과값 시점과 정확히 맞춥니다.
    for n in range(N_iter):
        # 업데이트를 먼저 수행 (SGD 루프 마지막에 c_sgd가 업데이트된 상태임을 반영)
        P = M @ P @ M + Noise
        final_loss.append(np.trace(H@P)/D)
        
    # 루프가 완전히 끝난(시간 T에 도달한) 시점의 최종 Loss 딱 하나만 반환하거나,
    # 궤적이 필요하다면 아래처럼 반환 시점을 조정해야 합니다.
    # final_loss = np.trace(H @ P) / D
    return final_loss # 최종 비교용 (리스트 형태로 반환해 기존 코드 호환)

def get_correlated_xi_converter(noise_type):
    """
    Args:
        noise_type (str): 'rademacher', 'centered_exponential', 'uniform'
    Returns:
        function: (torch.Tensor [Gaussian]) -> torch.Tensor [Target Distribution]
    Description:
        가우시안 난수 z를 입력받아, Inverse CDF를 통해 타겟 분포로 변환합니다.
        이렇게 하면 z와 변환된 값 사이에 강한 양의 상관관계가 생깁니다.
    """
    if noise_type == 'rademacher':
        # Gaussian Z가 0보다 크면 1, 작으면 -1 (부호만 가져감)
        # 이렇게 해도 Mean=0, Var=1 유지됨
        return lambda z: torch.where(z >= 0, torch.tensor(1.0), torch.tensor(-1.0))

    elif noise_type == 'uniform':
        limit = np.sqrt(3) # Var=1을 맞추기 위한 한계값
        # 1. Gaussian -> Uniform(0, 1) 변환 (CDF 사용)
        # 2. Uniform(0, 1) -> Uniform(-limit, limit) 변환 (Inverse CDF)
        return lambda z: (0.5 * (1 + torch.erf(z / np.sqrt(2)))) * (2 * limit) - limit

    elif noise_type == 'centered_exponential':
        # 1. Gaussian -> Uniform(0, 1)
        # 2. Uniform(0, 1) -> Exponential(1) -> Centered (Inverse CDF: -ln(1-U))
        return lambda z: -torch.log(1 - (0.5 * (1 + torch.erf(z / np.sqrt(2)))).clamp(max=1-1e-7)) - 1.0

    else:
        raise ValueError(f"Unknown noise_type: {noise_type}")

def get_analytical_moments(H, q, c_init, eta, T):
    """
    SME의 정확한 Mean과 Variance 계산
    """
    lambdas, V = eigh(H)  
    c0_tilde = V.T @ c_init
    Q_mat = np.diag(q)
    
    # Effective Diffusion Matrix
    S = eta * (H @ Q_mat @ H.T)
    S_tilde = V.T @ S @ V
    
    Li_plus_Lj = lambdas[:, None] + lambdas[None, :]
    Li_plus_Lj[np.abs(Li_plus_Lj) < 1e-9] = 1e-9 
    
    exp_factor = np.exp(-Li_plus_Lj * T)
    Sigma_tilde = (S_tilde / Li_plus_Lj) * (1 - exp_factor)
    mu_tilde = c0_tilde * np.exp(-lambdas * T)
    
    exact_mean = np.sum(mu_tilde**2) + np.trace(Sigma_tilde)
    
    term1 = 2 * np.trace(Sigma_tilde @ Sigma_tilde)
    term2 = 4 * (mu_tilde @ Sigma_tilde @ mu_tilde)
    exact_var = term1 + term2
    
    return exact_mean, exact_var