import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

# 1. Leer metadatos del archivo de texto
output_dir = 'output_1_equation/'

with open(output_dir + 'metadata.txt', 'r') as f:
    N = int(f.readline().strip())
    L = float(f.readline().strip())
    n_snaps = int(f.readline().strip())
    beta = float(f.readline().strip())

history_G = np.fromfile(output_dir + 'history_G.bin', dtype=np.float64).reshape((n_snaps, N, N))

history_r = np.fromfile(output_dir + 'history_r.bin', dtype=np.float64).reshape((n_snaps, N, N))

history_t = np.fromfile(output_dir + 'history_t.bin', dtype=np.float64)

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
    rG = history_G[frame]
    rr = history_r[frame]

    # Local composition contrast
    total = rG + rr
    contrast = np.zeros_like(total)

    mask = total > 1e-12
    contrast[mask] = (rG[mask] - rr[mask]) / total[mask]

    # RGB representation
    rgb_map = np.zeros((N, N, 3))

    # Green dominance
    green_mask = contrast > 0
    rgb_map[:, :, 1] = np.clip(contrast, 0.0, 1.0)

    # Red dominance
    red_mask = contrast < 0
    rgb_map[:, :, 0] = np.clip(-contrast, 0.0, 1.0)

    im.set_array(rgb_map)

    title_text.set_text(
        f'C++ Sim: t = {t_val:.1f} min | '
        f'Composition contrast (β = {beta})'
    )

    return [im, title_text]


anim = FuncAnimation(
    fig, update, frames=n_snaps, interval=150, blit=True
)
anim.save('sorting_cpp_simulation.gif', writer='pillow', fps=5)
plt.show()

