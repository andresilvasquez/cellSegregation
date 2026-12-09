import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

# 1. Leer metadatos del archivo de texto
output_dir = 'output/'

with open(output_dir + 'metadata.txt', 'r') as f:
    N = int(f.readline().strip())
    L = float(f.readline().strip())
    n_snaps = int(f.readline().strip())
    beta = float(f.readline().strip())

history_g = np.fromfile(output_dir + 'history_g.bin', dtype=np.float64).reshape(
    (n_snaps, N, N)
)
history_gp = np.fromfile(output_dir + 'history_gp.bin', dtype=np.float64).reshape(
    (n_snaps, N, N)
)
history_r = np.fromfile(output_dir + 'history_r.bin', dtype=np.float64).reshape(
    (n_snaps, N, N)
)
history_t = np.fromfile(output_dir + 'history_t.bin', dtype=np.float64)

rho_r_mean = np.mean(history_r, axis=(1, 2))
rho_r_std = np.std(history_r, axis=(1, 2))
rho_g_mean = np.mean(history_g + history_gp, axis=(1, 2))
rho_g_std = np.std(history_g + history_gp, axis=(1, 2))

relative_fluctuations_r = rho_r_std / rho_r_mean
relative_fluctuations_g = rho_g_std / rho_g_mean

plt.figure(figsize=(7, 4))
plt.plot(history_t, relative_fluctuations_r, label='Red particles')
plt.plot(history_t, relative_fluctuations_g, label='Green particles')
plt.xlabel('Time (min)')
plt.ylabel(r'$\sigma_{\rho}/\langle\rho\rangle$')
plt.title('Relative density fluctuations of red and green particles')
plt.grid()
plt.show()

cell_area = (np.pi / 4.0) * (30.0**2)
rho0 = 0.20 / cell_area

print(
    f'Datos cargados exitosamente: {n_snaps} fotogramas (N={N}, L={L} μm),'
    f' t_max={history_t[-1]} min.'
)

# 3. Animación Bicolor RGB (Exacta Celda 6)
fig, ax = plt.subplots(figsize=(6.5, 6))
rgb_init = np.zeros((N, N, 3))
im = ax.imshow(rgb_init, extent=[0, L, 0, L], origin='lower')
title_text = ax.set_title('', fontsize=11, fontweight='bold')
ax.set_xlabel('x (μm)')
ax.set_ylabel('y (μm)')

def update(frame):
  t_val = history_t[frame]
  rg = history_g[frame]
  rgp = history_gp[frame]
  rr = history_r[frame]
  rG = rg + rgp

  delta_r_rel = (rr - rho0) / rho0 * 100.0 if rho0 > 0 else rr
  delta_G_rel = (rG - rho0) / rho0 * 100.0 if rho0 > 0 else rG
  
  r_norm = np.clip(delta_r_rel / 5.0, 0.0, 1.0)
  g_norm = np.clip(delta_G_rel / 5.0, 0.0, 1.0)
  '''
  r_norm = (delta_r_rel - delta_r_rel.min()) / (
      delta_r_rel.max() - delta_r_rel.min() + 1e-12
  )
  g_norm = (delta_G_rel - delta_G_rel.min()) / (
      delta_G_rel.max() - delta_G_rel.min() + 1e-12
  )
'''
  rgb_map = np.zeros((N, N, 3))
  rgb_map[:, :, 0] = r_norm
  rgb_map[:, :, 1] = g_norm

  im.set_array(rgb_map)
  title_text.set_text(
      f'C++ Sim: t = {t_val:.1f} min | Sorting Bicolor (β = {beta})'
  )
  return [im, title_text]

anim = FuncAnimation(
    fig, update, frames=n_snaps, interval=150, blit=True
)
anim.save('sorting_cpp_simulation.gif', writer='pillow', fps=5)
plt.show()

