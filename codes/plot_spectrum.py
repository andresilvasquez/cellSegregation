
import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. Load simulation data
# --------------------------------------------------

output_dir = "output/"

with open(output_dir + "metadata.txt", "r") as f:
    N = int(f.readline().strip())
    L = float(f.readline().strip())
    n_snaps = int(f.readline().strip())
    beta = float(f.readline().strip())

history_g = np.fromfile(
    output_dir + "history_g.bin", dtype=np.float64
).reshape(n_snaps, N, N)

history_gp = np.fromfile(
    output_dir + "history_gp.bin", dtype=np.float64
).reshape(n_snaps, N, N)

history_r = np.fromfile(
    output_dir + "history_r.bin", dtype=np.float64
).reshape(n_snaps, N, N)

history_t = np.fromfile(
    output_dir + "history_t.bin", dtype=np.float64
)

history_G = history_g + history_gp
history_total = history_r + history_G

# Mean densities from the initial condition
rho_r0 = np.mean(history_r[0])
rho_G0 = np.mean(history_G[0])

# Relative composition fluctuations
history_comp = (
    (history_r - rho_r0) / rho_r0
    - (history_G - rho_G0) / rho_G0
)

print(f"N = {N}, L = {L} μm")
print(f"Snapshots = {n_snaps}")
print(f"Initial red density = {rho_r0:.6e}")
print(f"Initial green density = {rho_G0:.6e}")


# --------------------------------------------------
# 2. Fourier wave-number grid
# --------------------------------------------------

dx = L / N

kx = 2.0 * np.pi * np.fft.fftfreq(N, d=dx)
ky = 2.0 * np.pi * np.fft.fftfreq(N, d=dx)

KX, KY = np.meshgrid(kx, ky, indexing="ij")
K = np.sqrt(KX**2 + KY**2)

# Fundamental wave number
dk = 2.0 * np.pi / L

# Assign each Fourier mode to a radial bin
k_bins = np.rint(K / dk).astype(int)

# Exclude k = 0 (mean density)
n_bins = k_bins.max() + 1
valid = k_bins > 0

k_values = np.arange(n_bins) * dk
k_values = k_values[1:]

bin_indices = k_bins[valid]


# --------------------------------------------------
# 3. Calculate radial Fourier power spectrum
# --------------------------------------------------

def radial_spectrum(field):

    # Remove mean density
    fluctuation = field - np.mean(field)

    # Normalized 2D Fourier transform
    fft_field = np.fft.fft2(fluctuation) / (N * N)

    # Power spectrum
    power = np.abs(fft_field)**2

    # Radial average
    sums = np.bincount(
        bin_indices,
        weights=power[valid],
        minlength=n_bins
    )

    counts = np.bincount(
        bin_indices,
        minlength=n_bins
    )

    spectrum = np.zeros(n_bins)

    nonzero = counts > 0
    spectrum[nonzero] = sums[nonzero] / counts[nonzero]

    return spectrum[1:]


# --------------------------------------------------
# 4. Calculate spectra at every snapshot
# --------------------------------------------------

fields = {
    "Red": history_r,
    "Green": history_G,
    "Total density": history_total,
    "Composition": history_comp
}

spectra = {}

for name, history in fields.items():

    S = np.zeros((n_snaps, len(k_values)))

    for i in range(n_snaps):
        S[i] = radial_spectrum(history[i])

    spectra[name] = S


# --------------------------------------------------
# 5. Plot Fourier spectra as heatmaps
# --------------------------------------------------

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

for ax, (name, S) in zip(axes.flat, spectra.items()):

    # Avoid log10(0)
    S_log = np.log10(S + 1e-30)

    mesh = ax.pcolormesh(
        k_values,
        history_t,
        S_log,
        shading="auto",
        cmap="viridis"
    )

    ax.set_title(name)
    ax.set_xlabel(r"$k$ ($\mu$m$^{-1}$)")
    ax.set_ylabel("Time (min)")

    fig.colorbar(mesh, ax=ax, label=r"$\log_{10} S(k,t)$")

fig.suptitle(
    f"Fourier mode evolution (β = {beta})",
    fontsize=14
)

plt.tight_layout()
plt.savefig("output/fourier_evolution.png", dpi=200)
plt.show()



# --------------------------------------------------
# 6. Relative Fourier power: S(k,t) / S(k,0)
# --------------------------------------------------

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

for ax, (name, S) in zip(axes.flat, spectra.items()):

    # Avoid division by zero for modes absent initially
    S0 = S[0]

    valid_modes = S0 > 1e-28

    ratio = np.full_like(S, np.nan)
    ratio[:, valid_modes] = (
        S[:, valid_modes] / S0[valid_modes]
    )

    log_ratio = np.log10(np.maximum(ratio, 1e-30))

    mesh = ax.pcolormesh(
        k_values,
        history_t,
        log_ratio,
        shading="auto",
        cmap="RdBu_r",
        vmin=-2,
        vmax=2
    )

    ax.set_title(name)
    ax.set_xlabel(r"$k$ ($\mu$m$^{-1}$)")
    ax.set_ylabel("Time (min)")

    fig.colorbar(
        mesh,
        ax=ax,
        label=r"$\log_{10}[S(k,t)/S(k,0)]$"
    )

fig.suptitle("Relative Fourier power evolution")
plt.tight_layout()
plt.savefig("output/fourier_relative_evolution.png", dpi=200)
plt.show()


# --------------------------------------------------
# 7. Estimate growth rate of each Fourier mode
# --------------------------------------------------

from scipy.stats import linregress

growth_rates = np.full(len(k_values), np.nan)

# Fit over the full simulation time
for j in range(len(k_values)):

    S = spectra["Composition"][:, j]

    if np.any(S <= 1e-28):
        continue

    log_S = np.log(S)

    slope, intercept, r_value, p_value, std_err = (
        linregress(history_t, log_S)
    )

    # S ~ exp(2 lambda t)
    growth_rates[j] = slope / 2.0


plt.figure(figsize=(8, 5))

plt.plot(k_values, growth_rates, '.-')
plt.axhline(0, linestyle='--', color='black')

plt.xlabel(r"$k$ ($\mu$m$^{-1}$)")
plt.ylabel(r"Growth rate $\lambda(k)$ (min$^{-1}$)")
plt.title("Fourier growth rate: composition")
plt.grid()
plt.tight_layout()

plt.savefig("output/fourier_growth_rates.png", dpi=200)
plt.show()
