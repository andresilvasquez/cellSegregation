#ifndef FUNCTIONS_HPP
#define FUNCTIONS_HPP

#include <iostream>
#include <iomanip>
#include <chrono>
#include <vector>
#include <complex>
#include <cmath>
#include <fstream>
#include <random>
#include <algorithm>
#include <fftw3.h>
#include <filesystem>
#include <system_error>

// Complex number alias
using Complex = std::complex<double>;

// Inline 2D-to-1D index converter (Row-Major Order)
inline int idx(int i, int j, int N) {
    return i * N + j;
}

// ============================================================
// SIMULATION PARAMETERS STRUCTURE
// ============================================================
struct SimParams {
    double v = 1.2;                                      // Cell velocity [μm/min]
    double sigma = 30.0;                                 // Cell diameter [μm]
    double Pe = 1000.0;                                  // Péclet number
    double D_sim = 3.6e5;                                // Simulation diffusion factor
    double tau_p = 0.002;                                // Persistence time scale
    double D_R_plus = 0.0;                               // Active state persistence
    double beta = 2.15;                                  // Cooperativity exponent
    double D_T = (v * sigma) / Pe;                  // Translational diffusion [μm²/min]
    double D_R = (D_sim * D_T) / (sigma * sigma);        // Rotational diffusion [1/min]
    double dt_phys = (sigma * sigma) / D_T;              // Physical time scale [min]
    double alpha = 1.0 / (tau_p * dt_phys);              // Deactivation rate [1/min]
    double cell_area = (M_PI / 4.0) * (sigma * sigma);     // Cell area [μm²]
    double gamma = 0.0;                                  // Activation coupling constant

    void update_gamma() {
        gamma = v * std::pow(sigma, 2.0 * beta - 1.0);
    }
};

// ============================================================
// GRID & SPECTRAL SPACE STRUCTURE
// ============================================================
struct Grid2D {
    double L;
    int N;
    double dx;
    std::vector<double> kx;
    std::vector<double> ky;
    std::vector<double> K2; // Flattened 1D array of size N*N (∇²  -> -K²)
    std::vector<double> K4; // Flattened 1D array of size N*N (∇⁴  -> K⁴)

    fftw_plan plan_forward;
    fftw_plan plan_backward;
};

// ============================================================
// FIELDS STRUCTURE (CONTINUOUS 1D MEMORY BUFFERS)
// ============================================================
struct Fields2D {
    // Real space densities (size N*N)
    std::vector<double> rho_g;
    std::vector<double> rho_gp;
    std::vector<double> rho_r;

    // Fourier space transforms (size N*N)
    std::vector<Complex> g_hat;
    std::vector<Complex> gp_hat;
    std::vector<Complex> r_hat;
};

// ============================================================
// 1. SETUP GRID AND SPECTRAL OPERATORS
// ============================================================
inline Grid2D setup_grid(double L, int N) {
    Grid2D grid;
    grid.L = L;
    grid.N = N;
    grid.dx = L / N;

    grid.kx.resize(N);
    grid.ky.resize(N);
    grid.K2.resize(N * N);
    grid.K4.resize(N * N);

    // Compute angular wave frequencies
    for (int i = 0; i < N; ++i) {
        double freq = (i < N / 2) ? i : (i - N);
        grid.kx[i] = (2.0 * M_PI / L) * freq;
        grid.ky[i] = (2.0 * M_PI / L) * freq;
    }

    // Populate 1D flattened matrices for K^2 and K^4 operators
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            int index = idx(i, j, N);
            double k2_val = grid.kx[j] * grid.kx[j] + grid.ky[i] * grid.ky[i];
            grid.K2[index] = k2_val;
            grid.K4[index] = k2_val * k2_val;
        }
    }

    // Initialize FFTW 2D plans on 1D contiguous memory
    std::vector<Complex> dummy(N * N);
    grid.plan_forward = fftw_plan_dft_2d(N, N,
        reinterpret_cast<fftw_complex*>(dummy.data()),
        reinterpret_cast<fftw_complex*>(dummy.data()),
        FFTW_FORWARD, FFTW_ESTIMATE);

    grid.plan_backward = fftw_plan_dft_2d(N, N,
        reinterpret_cast<fftw_complex*>(dummy.data()),
        reinterpret_cast<fftw_complex*>(dummy.data()),
        FFTW_BACKWARD, FFTW_ESTIMATE);

    return grid;
}

// FFT & IFFT Execution Wrappers
inline void fft2(const std::vector<Complex>& in, std::vector<Complex>& out, const Grid2D& grid) {
    out = in;
    fftw_execute_dft(grid.plan_forward,
        reinterpret_cast<fftw_complex*>(out.data()),
        reinterpret_cast<fftw_complex*>(out.data()));
}

inline void ifft2(const std::vector<Complex>& in, std::vector<Complex>& out, const Grid2D& grid) {
    out = in;
    fftw_execute_dft(grid.plan_backward,
        reinterpret_cast<fftw_complex*>(out.data()),
        reinterpret_cast<fftw_complex*>(out.data()));
    
    // Normalize unscaled FFTW inverse transform
    double norm = 1.0 / (grid.N * grid.N);
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] *= norm;
    }
}

// ============================================================
// 2. INITIALIZATION OF DENSITY FIELDS (SUPPORTS ZERO FRACTIONS)
// ============================================================
inline Fields2D initialize_fields(double phi_green, double phi_red, const Grid2D& grid, double amplitude_ratio = 0.0) {
    int N = grid.N;
    int total_cells = N * N;

    Fields2D fields;
    fields.rho_g.assign(total_cells, 0.0);
    fields.rho_gp.assign(total_cells, 0.0);
    fields.rho_r.assign(total_cells, 0.0);
    fields.g_hat.resize(total_cells);
    fields.gp_hat.resize(total_cells);
    fields.r_hat.resize(total_cells);

    SimParams params;
    double rho0_g = phi_green / params.cell_area;
    double rho0_r = phi_red / params.cell_area;

    std::mt19937 gen(42); // Fixed random seed for reproducibility

    // Auxiliary initialization function
    auto initialize_species = [&](std::vector<double>& rho, double rho0) {
        std::normal_distribution<double> dist(0.0, amplitude_ratio * rho0);
        double sum_noise = 0.0;
        for (int i = 0; i < total_cells; ++i) {
            double noise = dist(gen);
            rho[i] = noise;
            sum_noise += noise;
        }
        double mean_noise = sum_noise / total_cells;
        for (int i = 0; i < total_cells; ++i) {
            rho[i] = rho0 + (rho[i] - mean_noise);
        }
    };

    // Initialize species
    if (phi_green > 0.0) {
        initialize_species(fields.rho_g, rho0_g);
    }

    if (phi_red > 0.0) {
        initialize_species(fields.rho_r, rho0_r);
    }

    // Convert initial real space configurations to complex Fourier space
    std::vector<Complex> temp_in(total_cells);

    for (int i = 0; i < total_cells; ++i) temp_in[i] = fields.rho_g[i];
    fft2(temp_in, fields.g_hat, grid);

    for (int i = 0; i < total_cells; ++i) temp_in[i] = fields.rho_gp[i];
    fft2(temp_in, fields.gp_hat, grid);

    for (int i = 0; i < total_cells; ++i) temp_in[i] = fields.rho_r[i];
    fft2(temp_in, fields.r_hat, grid);

    return fields;
}


// ============================================================
// 3. RIGHT-HAND SIDE COMPUTATION (SPATIAL DERIVATIVES)
// ============================================================
inline void compute_rhs(const std::vector<Complex>& g_hat,
                        const std::vector<Complex>& gp_hat,
                        const std::vector<Complex>& r_hat,
                        std::vector<Complex>& dg_hat,
                        std::vector<Complex>& dgp_hat,
                        std::vector<Complex>& dr_hat,
                        const Grid2D& grid, const SimParams& p)
{
    int total_cells = grid.N * grid.N;
    std::vector<Complex> temp_c(total_cells);

    // A. Inverse FFT: densities in real space
    std::vector<double> rg(total_cells), rgp(total_cells), rr(total_cells);
    ifft2(g_hat, temp_c, grid);
    for (int i = 0; i < total_cells; ++i)
        rg[i] = std::max(temp_c[i].real(), 0.0);
    ifft2(gp_hat, temp_c, grid);
    for (int i = 0; i < total_cells; ++i)
        rgp[i] = std::max(temp_c[i].real(), 0.0);
    ifft2(r_hat, temp_c, grid);
    for (int i = 0; i < total_cells; ++i)
        rr[i] = std::max(temp_c[i].real(), 0.0);

    // B. Fourier-space Laplacians of rho_g and rho_gp
    std::vector<Complex> lap_g_hat(total_cells), lap_gp_hat(total_cells);
    for (int i = 0; i < total_cells; ++i) {
        lap_g_hat[i]  = -grid.K2[i] * g_hat[i];
        lap_gp_hat[i] = -grid.K2[i] * gp_hat[i];
    }
    // Inverse FFT: Laplacians in real space
    std::vector<Complex> lap_g_real(total_cells), lap_gp_real(total_cells);
    ifft2(lap_g_hat, lap_g_real, grid);
    ifft2(lap_gp_hat, lap_gp_real, grid);

    // C. Construct local terms in real space
    std::vector<double> A_g(total_cells), A_gp(total_cells);
    std::vector<double> delta_0(total_cells);
    std::vector<double> J_rxn(total_cells);
    for (int i = 0; i < total_cells; ++i) {
        // rho_r^beta
        double rr_beta = std::pow(rr[i], p.beta);
        // Delta_0
        delta_0[i] = p.D_R * p.D_R_plus + p.D_R * p.alpha + p.D_R_plus * p.gamma * rr_beta;
        // Reaction term
        J_rxn[i] = p.gamma * rr_beta * rg[i] - p.alpha * rgp[i];
        // A_g
        A_g[i] = (p.D_R_plus + p.alpha) * rg[i] + p.alpha * rgp[i] - p.D_T * lap_g_real[i].real();
        // A_gp
        A_gp[i] = p.D_R_plus * rgp[i] - p.D_T * lap_gp_real[i].real() + p.gamma * rr_beta * (rg[i] + rgp[i]);
    }

    // D. Fourier-space contributions from the polarization terms
    std::vector<Complex> Q_g_hat(total_cells), Q_gp_hat(total_cells);
    if (p.D_R_plus == 0.0) {
        // SPECIAL CASE:
        // Delta_0 = D_R * alpha (spatially constant).
        // Therefore:
        // FFT[(1/Delta_0) * Laplacian(A)]
        // = (-k^2 / Delta_0) * FFT[A]
        std::vector<Complex> A_g_hat(total_cells), A_gp_hat(total_cells);
        for (int i = 0; i < total_cells; ++i)
            temp_c[i] = A_g[i];
        fft2(temp_c, A_g_hat, grid);
        for (int i = 0; i < total_cells; ++i)
            temp_c[i] = A_gp[i];
        fft2(temp_c, A_gp_hat, grid);
        double delta_constant = p.D_R * p.alpha;
        for (int i = 0; i < total_cells; ++i) {
            double k2 = grid.K2[i];
            Q_g_hat[i]  = -k2 * A_g_hat[i] / delta_constant;
            Q_gp_hat[i] = -k2 * A_gp_hat[i] / delta_constant;
        }
    } else {
        // GENERAL CASE:
        // Delta_0 depends on rho_r(x).
        // We must apply the Laplacian first, then divide in real space.
        std::vector<Complex> A_g_hat(total_cells), A_gp_hat(total_cells);
        std::vector<Complex> lap_A_g_hat(total_cells), lap_A_gp_hat(total_cells);
        std::vector<Complex> lap_A_g_real(total_cells), lap_A_gp_real(total_cells);
        // Forward FFT of A_g and A_gp
        for (int i = 0; i < total_cells; ++i)
            temp_c[i] = A_g[i];
        fft2(temp_c, A_g_hat, grid);
        for (int i = 0; i < total_cells; ++i)
            temp_c[i] = A_gp[i];
        fft2(temp_c, A_gp_hat, grid);
        // Apply Laplacian in Fourier space
        for (int i = 0; i < total_cells; ++i) {
            double k2 = grid.K2[i];
            lap_A_g_hat[i]  = -k2 * A_g_hat[i];
            lap_A_gp_hat[i] = -k2 * A_gp_hat[i];
        }
        // Inverse FFT: Laplacians in real space
        ifft2(lap_A_g_hat, lap_A_g_real, grid);
        ifft2(lap_A_gp_hat, lap_A_gp_real, grid);
        // Divide pointwise by Delta_0 in real space
        for (int i = 0; i < total_cells; ++i)
            temp_c[i] = lap_A_g_real[i].real() / delta_0[i];
        // Forward FFT of the divided result
        fft2(temp_c, Q_g_hat, grid);
        for (int i = 0; i < total_cells; ++i)
            temp_c[i] = lap_A_gp_real[i].real() / delta_0[i];
        fft2(temp_c, Q_gp_hat, grid);
    }

    // E. Fourier transform of reaction term
    std::vector<Complex> J_rxn_hat(total_cells);
    for (int i = 0; i < total_cells; ++i)
        temp_c[i] = J_rxn[i];
    fft2(temp_c, J_rxn_hat, grid);


    // F. Assemble Fourier-space time derivatives
    double D_r = p.D_T + (p.v * p.v) / (2.0 * p.D_R);
    double kappa_r = (p.v * p.v * p.D_T) / (2.0 * p.D_R);
    for (int i = 0; i < total_cells; ++i) {
        double k2 = grid.K2[i];
        double k4 = grid.K4[i];
        // Red evolution
        dr_hat[i] = -D_r * k2 * r_hat[i] + kappa_r * k4 * r_hat[i];
        // Green evolution
        dg_hat[i] = -p.D_T * k2 * g_hat[i] + 0.5 * p.v * p.v * Q_g_hat[i] - J_rxn_hat[i];
        // Green-plus evolution
        dgp_hat[i] = -p.D_T * k2 * gp_hat[i] + 0.5 * p.v * p.v * Q_gp_hat[i] + J_rxn_hat[i];
    }
}

// ============================================================
// 4. RUNGE-KUTTA 4 TIME INTEGRATOR AND BINARY DATA EXPORT
// ============================================================
inline void run_simulation(double dt_sim, double t_final, int save_every,
                           Fields2D& fields, double beta, const Grid2D& grid) 
{
    SimParams p;
    p.beta = beta;
    p.update_gamma();

    int total_cells = grid.N * grid.N;
    int n_steps = static_cast<int>(t_final / dt_sim);

    std::filesystem::create_directories("output");
    std::ofstream fg("output/history_g.bin", std::ios::binary);
    std::ofstream fgp("output/history_gp.bin", std::ios::binary);
    std::ofstream fr("output/history_r.bin", std::ios::binary);
    std::ofstream ft("output/history_t.bin", std::ios::binary);

    std::vector<Complex> g = fields.g_hat, gp = fields.gp_hat, r = fields.r_hat;
    std::vector<Complex> k1_g(total_cells), k1_gp(total_cells), k1_r(total_cells);
    std::vector<Complex> k2_g(total_cells), k2_gp(total_cells), k2_r(total_cells);
    std::vector<Complex> k3_g(total_cells), k3_gp(total_cells), k3_r(total_cells);
    std::vector<Complex> k4_g(total_cells), k4_gp(total_cells), k4_r(total_cells);
    std::vector<Complex> tmp_g(total_cells), tmp_gp(total_cells), tmp_r(total_cells);

    int n_saved = 0;

    auto save_frame = [&](double t) {
        std::vector<Complex> temp_real(total_cells);
        std::vector<double> real_out(total_cells);

        ifft2(g, temp_real, grid);
        for (int i = 0; i < total_cells; ++i) real_out[i] = temp_real[i].real();
        fg.write(reinterpret_cast<const char*>(real_out.data()), total_cells * sizeof(double));

        ifft2(gp, temp_real, grid);
        for (int i = 0; i < total_cells; ++i) real_out[i] = temp_real[i].real();
        fgp.write(reinterpret_cast<const char*>(real_out.data()), total_cells * sizeof(double));

        ifft2(r, temp_real, grid);
        for (int i = 0; i < total_cells; ++i) real_out[i] = temp_real[i].real();
        fr.write(reinterpret_cast<const char*>(real_out.data()), total_cells * sizeof(double));

        ft.write(reinterpret_cast<const char*>(&t), sizeof(double));
        n_saved++;
    };

    // Save initial state (t = 0 min)
    save_frame(0.0);

    auto start_time = std::chrono::high_resolution_clock::now();

    for (int step = 1; step <= n_steps; ++step) {
        // Step k1
        compute_rhs(g, gp, r, k1_g, k1_gp, k1_r, grid, p);

        // Step k2
        for (int i = 0; i < total_cells; ++i) {
            tmp_g[i] = g[i] + 0.5 * dt_sim * k1_g[i];
            tmp_gp[i] = gp[i] + 0.5 * dt_sim * k1_gp[i];
            tmp_r[i] = r[i] + 0.5 * dt_sim * k1_r[i];
        }
        compute_rhs(tmp_g, tmp_gp, tmp_r, k2_g, k2_gp, k2_r, grid, p);

        // Step k3
        for (int i = 0; i < total_cells; ++i) {
            tmp_g[i] = g[i] + 0.5 * dt_sim * k2_g[i];
            tmp_gp[i] = gp[i] + 0.5 * dt_sim * k2_gp[i];
            tmp_r[i] = r[i] + 0.5 * dt_sim * k2_r[i];
        }
        compute_rhs(tmp_g, tmp_gp, tmp_r, k3_g, k3_gp, k3_r, grid, p);

        // Step k4
        for (int i = 0; i < total_cells; ++i) {
            tmp_g[i] = g[i] + dt_sim * k3_g[i];
            tmp_gp[i] = gp[i] + dt_sim * k3_gp[i];
            tmp_r[i] = r[i] + dt_sim * k3_r[i];
        }
        compute_rhs(tmp_g, tmp_gp, tmp_r, k4_g, k4_gp, k4_r, grid, p);

        // RK4 State Update
        for (int i = 0; i < total_cells; ++i) {
            g[i] += (dt_sim / 6.0) * (k1_g[i] + 2.0 * k2_g[i] + 2.0 * k3_g[i] + k4_g[i]);
            gp[i] += (dt_sim / 6.0) * (k1_gp[i] + 2.0 * k2_gp[i] + 2.0 * k3_gp[i] + k4_gp[i]);
            r[i] += (dt_sim / 6.0) * (k1_r[i] + 2.0 * k2_r[i] + 2.0 * k3_r[i] + k4_r[i]);
        }

        if (step % save_every == 0 || step == n_steps) {
            save_frame(step * dt_sim);
        }

        // Progress bar
        int progress = static_cast<int>(100.0 * step / n_steps);

        if (step % std::max(1, n_steps / 100) == 0 || step == n_steps) {
            const int bar_width = 40;
            int filled = bar_width * progress / 100;

            std::cout << "\r[";
            for (int i = 0; i < bar_width; ++i) {
                std::cout << (i < filled ? '=' : ' ');
            }

            std::cout << "] "
                    << std::setw(3) << progress << "%"
                    << " (" << step << "/" << n_steps << ")"
                    << std::flush;
        }
    }

    auto end_time = std::chrono::high_resolution_clock::now();

    double elapsed_seconds = std::chrono::duration<double>(end_time - start_time).count();

    std::cout << "\nExecution time: "
            << elapsed_seconds << " seconds ("
            << elapsed_seconds / 60.0 << " minutes)"
            << std::endl;

    // Export metadata text file for Python reader
    std::ofstream fmeta("output/metadata.txt");
    fmeta << grid.N << "\n" << grid.L << "\n" << n_saved << "\n" << beta << "\n";
    fmeta.close();

    std::cout << "Simulation completed successfully. Frames saved: " << n_saved << std::endl;
}

#endif
