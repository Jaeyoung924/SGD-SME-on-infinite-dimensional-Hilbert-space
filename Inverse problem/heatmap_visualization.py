import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 기본 설정
# ==========================================
N_x = 30
epsilon = 0.1

x_1d = np.linspace(0,1,N_x)
X1,X2 = np.meshgrid(x_1d,x_1d)
grid_points = np.stack([X1.ravel(),X2.ravel()],axis=1)
N_grid = grid_points.shape[0]

x1 = grid_points[:,0]
x2 = grid_points[:,1]

# ==========================================
# target
# ==========================================
phi_bar_vals = (
    x1*(1-x1)*x2*(1-x2) * (
        1.00*np.exp(-35*((x1-0.2)**2 + (x2-0.8)**2))
        + 0.80*np.exp(-30*((x1-0.6)**2 + (x2-0.4)**2))
        + 0.65*np.exp(-28*((x1-0.3)**2 + (x2-0.2)**2))
    )
)

# ==========================================
# Figure 1 : truncated target (K=20)
# ==========================================
K_max = 20

k_range = np.arange(1,K_max+1)
K1,K2 = np.meshgrid(k_range,k_range)
modes = np.stack([K1.ravel(),K2.ravel()],axis=1)

sin1 = np.sin(np.pi*grid_points[:,0:1]*modes[:,0][None,:])
sin2 = np.sin(np.pi*grid_points[:,1:2]*modes[:,1][None,:])
E_matrix = 2*sin1*sin2

c_target = (E_matrix.T @ phi_bar_vals)/N_grid
phi_bar_proj_vals = E_matrix @ c_target

fig1,ax1 = plt.subplots(figsize=(4,4))

im1 = ax1.imshow(
    phi_bar_proj_vals.reshape(N_x,N_x),
    extent=[0,1,0,1],
    origin='lower'
)

# ax1.set_title(r'$\bar{\phi}^{(20)}(x)$')
fig1.colorbar(im1,ax=ax1)

# ==========================================
# gradient figures
# ==========================================
nabla_F_vals_list = []
nabla_F_xn_vals_list = []

for K_max in [2,4,8]:

    k_range = np.arange(1,K_max+1)
    K1,K2 = np.meshgrid(k_range,k_range)
    modes = np.stack([K1.ravel(),K2.ravel()],axis=1)
    M = modes.shape[0]

    lambda_k = np.pi**2*(modes[:,0]**2+modes[:,1]**2)
    weights = np.exp(-(epsilon**2*lambda_k)/2)

    sin1 = np.sin(np.pi*grid_points[:,0:1]*modes[:,0][None,:])
    sin2 = np.sin(np.pi*grid_points[:,1:2]*modes[:,1][None,:])

    E_matrix = 2*sin1*sin2
    E_weighted = E_matrix*weights[None,:]

    Gram_matrix = (E_weighted.T@E_weighted)/N_grid

    c_target = (E_matrix.T@phi_bar_vals)/N_grid
    c_bar = c_target

    c_phi = np.zeros(M)

    diff_sgd = c_phi-c_bar

    # deterministic gradient
    nabla_F = diff_sgd@Gram_matrix
    nabla_F_vals = (E_matrix@nabla_F).reshape(N_x,N_x)

    nabla_F_vals_list.append(nabla_F_vals)

    # stochastic gradient
    idxs = np.argmin((x1-0.6)**2+(x2-0.4)**2)

    e_weighted_xn = E_weighted[idxs]

    S_n = diff_sgd@e_weighted_xn

    nabla_F_xn = e_weighted_xn*S_n

    nabla_F_xn_vals = (E_matrix@nabla_F_xn).reshape(N_x,N_x)

    nabla_F_xn_vals_list.append(nabla_F_xn_vals)

# ==========================================
# 동일 color scale
# ==========================================
vmin2 = min(A.min() for A in nabla_F_vals_list)
vmax2 = max(A.max() for A in nabla_F_vals_list)

vmin3 = min(A.min() for A in nabla_F_xn_vals_list)
vmax3 = max(A.max() for A in nabla_F_xn_vals_list)

# ==========================================
# plot deterministic gradient
# ==========================================
fig2, axes2 = plt.subplots(1,3,figsize=(12,4))

# Figure3에서 했던 것과 동일한 방식으로 color scale
vmin2 = min(A.min() for A in nabla_F_vals_list)
vmax2 = max(A.max() for A in nabla_F_vals_list)

for i, K_max in enumerate([2,4,8]):

    im2 = axes2[i].imshow(
        nabla_F_vals_list[i],
        extent=[0,1,0,1],
        origin='lower',
        vmin=vmin2,
        vmax=vmax2
    )

    # axes2[i].set_title(rf'$K={K_max}$')

# fig2.suptitle(r'$\nabla F^{(K)}(\phi)(x)$')

# Figure3와 동일 방식 colorbar
cax = fig2.add_axes([0.92,0.15,0.02,0.7])
fig2.colorbar(im2, cax=cax)

# ==========================================
# plot stochastic gradient
# ==========================================
fig3, axes3 = plt.subplots(1,3,figsize=(12,4))

for i,K_max in enumerate([2,4,8]):

    im3 = axes3[i].imshow(
        nabla_F_xn_vals_list[i],
        extent=[0,1,0,1],
        origin='lower',
        vmin=vmin3,
        vmax=vmax3
    )
    
    # axes3[i].scatter(0.6,0.4,color=(217/255, 122/255, 43/255),s=30)
    axes3[i].scatter(x1[idxs], x2[idxs], color=(217/255,122/255,43/255), s=30)
    # axes3[i].set_title(rf'$K={K_max}$')

# fig3.suptitle(r'$\nabla F^{(K)}_{x^\prime}(\phi)(x)$')

# ----- 핵심 -----
cax = fig3.add_axes([0.92,0.15,0.02,0.7])   # colorbar 위치 직접 지정
fig3.colorbar(im3,cax=cax)
# ----------------

plt.show()