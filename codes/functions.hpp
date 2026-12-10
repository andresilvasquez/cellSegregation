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
#include <stdexcept>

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
    double beta = 2.14;                                  // Cooperativity exponent
    double k_rep = 2.4;                                // Steric repulsion coefficient  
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
    // Real space densities
    std::vector<double> rho_G;
    std::vector<double> rho_r;

    // Fourier space transforms
    std::vector<Complex> G_hat;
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
inline Fields2D initialize_fields(double phi_green, double phi_red, const Grid2D& grid, double amplitude_ratio = 0.01)
{
    int N = grid.N;
    int total_cells = N * N;

    Fields2D fields;

    fields.rho_G.assign(total_cells, 0.0);
    fields.rho_r.assign(total_cells, 0.0);

    fields.G_hat.resize(total_cells);
    fields.r_hat.resize(total_cells);

    SimParams params;

    double rho0_G = phi_green / params.cell_area;
    double rho0_r = phi_red / params.cell_area;

    std::mt19937 gen(42);

    // Auxiliary initialization function
    auto initialize_species = [&](std::vector<double>& rho, double rho0) {

        std::normal_distribution<double> dist(
            0.0,
            amplitude_ratio * rho0
        );

        double sum_noise = 0.0;

        for (int i = 0; i < total_cells; ++i) {
            double noise = dist(gen);
            rho[i] = noise;
            sum_noise += noise;
        }

        double mean_noise = sum_noise / total_cells;

        for (int i = 0; i < total_cells; ++i) {
            rho[i] = rho0 + (rho[i] - mean_noise); // mean zero noise
        }
    };

    // Initialize green total density
    if (phi_green > 0.0) {
        initialize_species(fields.rho_G, rho0_G);
    }

    // Initialize red density
    if (phi_red > 0.0) {
        initialize_species(fields.rho_r, rho0_r);
    }

    // Convert initial real-space fields to Fourier space
    std::vector<Complex> temp_in(total_cells);

    for (int i = 0; i < total_cells; ++i)
        temp_in[i] = fields.rho_G[i];

    fft2(temp_in, fields.G_hat, grid);

    for (int i = 0; i < total_cells; ++i)
        temp_in[i] = fields.rho_r[i];

    fft2(temp_in, fields.r_hat, grid);

    return fields;
}


// ============================================================
// 3. RIGHT-HAND SIDE COMPUTATION (SPATIAL DERIVATIVES)
// ============================================================
inline void compute_rhs(
    const std::vector<Complex>& G_hat,
    const std::vector<Complex>& r_hat,
    std::vector<Complex>& dG_hat,
    std::vector<Complex>& dr_hat,
    const Grid2D& grid,
    const SimParams& p
) {
    int N = grid.N;
    int total_cells = N * N;

    // A. INVERSE FFT: DENSITIES IN REAL SPACE
    std::vector<Complex> temp_c(total_cells);
    std::vector<double> G(total_cells);
    std::vector<double> r(total_cells);

    ifft2(G_hat, temp_c, grid);

    for (int i = 0; i < total_cells; ++i)
        G[i] = std::max(temp_c[i].real(), 0.0);

    ifft2(r_hat, temp_c, grid);

    for (int i = 0; i < total_cells; ++i)
        r[i] = std::max(temp_c[i].real(), 0.0);

    // B. SPECTRAL DERIVATIVES
    std::vector<Complex> grad_Gx_hat(total_cells);
    std::vector<Complex> grad_Gy_hat(total_cells);

    std::vector<Complex> grad_lapGx_hat(total_cells);
    std::vector<Complex> grad_lapGy_hat(total_cells);

    std::vector<Complex> grad_rx_hat(total_cells);
    std::vector<Complex> grad_ry_hat(total_cells);

    #pragma omp parallel for
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {

            int index = idx(i, j, N);

            double kx = grid.kx[j];
            double ky = grid.ky[i];
            double k2 = grid.K2[index];

            // Gradient of G
            grad_Gx_hat[index] = Complex(0.0, kx) * G_hat[index];
            grad_Gy_hat[index] = Complex(0.0, ky) * G_hat[index];

            // Gradient of Laplacian(G)
            grad_lapGx_hat[index] =
                Complex(0.0, kx) * (-k2 * G_hat[index]);

            grad_lapGy_hat[index] =
                Complex(0.0, ky) * (-k2 * G_hat[index]);

            // Gradient of red density
            grad_rx_hat[index] = Complex(0.0, kx) * r_hat[index];
            grad_ry_hat[index] = Complex(0.0, ky) * r_hat[index];
        }
    }

    // C. INVERSE FFT: GRADIENTS IN REAL SPACE
    std::vector<double> grad_Gx(total_cells);
    std::vector<double> grad_Gy(total_cells);

    std::vector<double> grad_lapGx(total_cells);
    std::vector<double> grad_lapGy(total_cells);

    std::vector<double> grad_rx(total_cells);
    std::vector<double> grad_ry(total_cells);

    auto inverse_to_real = [&](const std::vector<Complex>& input,
                               std::vector<double>& output) {

        ifft2(input, temp_c, grid);

        for (int i = 0; i < total_cells; ++i)
            output[i] = temp_c[i].real();
    };

    inverse_to_real(grad_Gx_hat, grad_Gx);
    inverse_to_real(grad_Gy_hat, grad_Gy);

    inverse_to_real(grad_lapGx_hat, grad_lapGx);
    inverse_to_real(grad_lapGy_hat, grad_lapGy);

    inverse_to_real(grad_rx_hat, grad_rx);
    inverse_to_real(grad_ry_hat, grad_ry);

    // D. CALCULATE SPATIALLY DEPENDENT COEFFICIENTS
    std::vector<double> D_G(total_cells);
    std::vector<double> kappa_G(total_cells);
    std::vector<double> A(total_cells);

    #pragma omp parallel for
    for (int i = 0; i < total_cells; ++i) {

        double r_beta = std::pow(r[i], p.beta); // rho_r^beta
        double r_beta_minus_1 = std::pow(r[i], p.beta - 1.0); // rho_r^(beta - 1)

        // alpha + gamma * rho_r^beta
        double denominator = p.alpha + p.gamma * r_beta;

        // Delta_0 = D_R * D_R_plus + D_R * alpha + D_R_plus * gamma * rho_r^beta
        double delta_0 = p.D_R * p.D_R_plus + p.D_R * p.alpha + p.D_R_plus * p.gamma * r_beta;

        if (denominator <= 0.0 || delta_0 <= 0.0) {
            throw std::runtime_error(
                "Non-positive denominator in green transport coefficients."
            );
        }

        // D_G = D_T + (v^2 / (2 * Delta_0)) * ( (D_R_plus * alpha + D_R * gamma * rho_r^beta) / denominator + denominator )
        D_G[i] = p.D_T + (p.v * p.v / (2.0 * delta_0)) * ( (p.D_R_plus * p.alpha + p.D_R * p.gamma * r_beta) / denominator + denominator );

        // kappa_G = v^2 * D_T / (2 * Delta_0)
        kappa_G[i] = (p.v * p.v * p.D_T) / (2.0 * delta_0);

        // A = (v^2 / (2 * Delta_0)) * ( (D_R - D_R_plus) * alpha * beta * gamma * rho_r^(beta - 1) ) / denominator^2
        A[i] = (p.v*p.v/(2.0*delta_0)) * ((p.D_R-p.D_R_plus)*p.alpha*p.beta*p.gamma*G[i] *r_beta_minus_1)/(denominator*denominator);
    }

    // E. CONSTRUCT GREEN FLUX IN REAL SPACE
    std::vector<double> flux_Gx(total_cells);
    std::vector<double> flux_Gy(total_cells);

    #pragma omp parallel for
    for (int i = 0; i < total_cells; ++i) {

        // F_G = D_G * grad(G)
        //       - kappa_G * grad(laplacian(G))
        //       + A * grad(r) + k_rep * G * (grad(G) + grad(r))

        double grad_total_x = grad_Gx[i] + grad_rx[i];
        double grad_total_y = grad_Gy[i] + grad_ry[i];

        flux_Gx[i] =
            D_G[i] * grad_Gx[i]
            - kappa_G[i] * grad_lapGx[i]
            + A[i] * grad_rx[i]
            + p.k_rep * G[i] * grad_total_x;

        flux_Gy[i] =
            D_G[i] * grad_Gy[i]
            - kappa_G[i] * grad_lapGy[i]
            + A[i] * grad_ry[i]
            + p.k_rep * G[i] * grad_total_y;
    }

    // F. FFT OF GREEN FLUX COMPONENTS
    std::vector<Complex> flux_Gx_hat(total_cells);
    std::vector<Complex> flux_Gy_hat(total_cells);

    for (int i = 0; i < total_cells; ++i)
        temp_c[i] = flux_Gx[i];

    fft2(temp_c, flux_Gx_hat, grid);

    for (int i = 0; i < total_cells; ++i)
        temp_c[i] = flux_Gy[i];

    fft2(temp_c, flux_Gy_hat, grid);

    // G. GREEN EVOLUTION: DIVERGENCE OF THE FLUX
    #pragma omp parallel for
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {

            int index = idx(i, j, N);

            double kx = grid.kx[j];
            double ky = grid.ky[i];

            dG_hat[index] =
                Complex(0.0, kx) * flux_Gx_hat[index]
                + Complex(0.0, ky) * flux_Gy_hat[index];
        }
    }

    // H. RED EVOLUTION
    double D_r =
        p.D_T + (p.v * p.v) / (2.0 * p.D_R);

    double kappa_r =
        (p.v * p.v * p.D_T) / (2.0 * p.D_R);


    // Construct red steric flux in real space
    std::vector<double> flux_rx(total_cells);
    std::vector<double> flux_ry(total_cells);

    #pragma omp parallel for
    for (int i = 0; i < total_cells; ++i) {

        double grad_total_x = grad_Gx[i] + grad_rx[i];
        double grad_total_y = grad_Gy[i] + grad_ry[i];

        flux_rx[i] = p.k_rep * r[i] * grad_total_x;
        flux_ry[i] = p.k_rep * r[i] * grad_total_y;
    }

    // FFT of red flux components
    std::vector<Complex> flux_rx_hat(total_cells);
    std::vector<Complex> flux_ry_hat(total_cells);

    for (int i = 0; i < total_cells; ++i)
        temp_c[i] = flux_rx[i];

    fft2(temp_c, flux_rx_hat, grid);

    for (int i = 0; i < total_cells; ++i)
        temp_c[i] = flux_ry[i];

    fft2(temp_c, flux_ry_hat, grid);


    // Red evolution: linear contribution + steric flux divergence
    #pragma omp parallel for
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {

            int index = idx(i, j, N);

            double kx = grid.kx[j];
            double ky = grid.ky[i];

            double k2 = grid.K2[index];
            double k4 = grid.K4[index];

            Complex div_rep =
                Complex(0.0, kx) * flux_rx_hat[index]
                + Complex(0.0, ky) * flux_ry_hat[index];

            dr_hat[index] =
                -D_r * k2 * r_hat[index]
                + kappa_r * k4 * r_hat[index]
                + div_rep;
        }
    }
}

// ============================================================
// 4. RUNGE-KUTTA 4 TIME INTEGRATOR AND BINARY DATA EXPORT
// ============================================================
inline void run_simulation(
    double dt_sim,
    double t_final,
    int save_every,
    Fields2D& fields,
    double beta,
    const Grid2D& grid
) {

    SimParams p;
    p.beta = beta;
    p.update_gamma();

    int total_cells = grid.N * grid.N;
    int n_steps = static_cast<int>(t_final / dt_sim);

    // ========================================================
    // A. OUTPUT FILES
    // ========================================================

    std::filesystem::create_directories("output");

    std::ofstream fG(
        "output/history_G.bin",
        std::ios::binary
    );

    std::ofstream fr(
        "output/history_r.bin",
        std::ios::binary
    );

    std::ofstream ft(
        "output/history_t.bin",
        std::ios::binary
    );


    // ========================================================
    // B. INITIAL CONDITIONS IN FOURIER SPACE
    // ========================================================

    std::vector<Complex> G = fields.G_hat;
    std::vector<Complex> r = fields.r_hat;


    // ========================================================
    // C. RK4 WORKING ARRAYS
    // ========================================================

    std::vector<Complex> k1_G(total_cells), k1_r(total_cells);
    std::vector<Complex> k2_G(total_cells), k2_r(total_cells);
    std::vector<Complex> k3_G(total_cells), k3_r(total_cells);
    std::vector<Complex> k4_G(total_cells), k4_r(total_cells);

    std::vector<Complex> tmp_G(total_cells), tmp_r(total_cells);


    int n_saved = 0;


    // ========================================================
    // D. SAVE FRAME FUNCTION
    // ========================================================

    auto save_frame = [&](double t) {

        std::vector<Complex> temp_real(total_cells);
        std::vector<double> real_out(total_cells);

        // Save G
        ifft2(G, temp_real, grid);

        for (int i = 0; i < total_cells; ++i)
            real_out[i] = temp_real[i].real();

        fG.write(
            reinterpret_cast<const char*>(real_out.data()),
            total_cells * sizeof(double)
        );

        // Save r
        ifft2(r, temp_real, grid);

        for (int i = 0; i < total_cells; ++i)
            real_out[i] = temp_real[i].real();

        fr.write(
            reinterpret_cast<const char*>(real_out.data()),
            total_cells * sizeof(double)
        );

        // Save time
        ft.write(
            reinterpret_cast<const char*>(&t),
            sizeof(double)
        );

        n_saved++;
    };


    // Save initial state
    save_frame(0.0);


    // ========================================================
    // E. TIME INTEGRATION: RK4
    // ========================================================

    auto start_time = std::chrono::high_resolution_clock::now();

    for (int step = 1; step <= n_steps; ++step) {

        // k1
        compute_rhs(
            G, r,
            k1_G, k1_r,
            grid, p
        );

        // k2
        #pragma omp parallel for
        for (int i = 0; i < total_cells; ++i) {

            tmp_G[i] = G[i] + 0.5 * dt_sim * k1_G[i];
            tmp_r[i] = r[i] + 0.5 * dt_sim * k1_r[i];
        }

        compute_rhs(
            tmp_G, tmp_r,
            k2_G, k2_r,
            grid, p
        );

        // k3
        #pragma omp parallel for
        for (int i = 0; i < total_cells; ++i) {

            tmp_G[i] = G[i] + 0.5 * dt_sim * k2_G[i];
            tmp_r[i] = r[i] + 0.5 * dt_sim * k2_r[i];
        }

        compute_rhs(
            tmp_G, tmp_r,
            k3_G, k3_r,
            grid, p
        );

        // k4
        #pragma omp parallel for
        for (int i = 0; i < total_cells; ++i) {

            tmp_G[i] = G[i] + dt_sim * k3_G[i];
            tmp_r[i] = r[i] + dt_sim * k3_r[i];
        }

        compute_rhs(
            tmp_G, tmp_r,
            k4_G, k4_r,
            grid, p
        );

        // RK4 STATE UPDATE
        #pragma omp parallel for
        for (int i = 0; i < total_cells; ++i) {

            G[i] += (dt_sim / 6.0) *
                (k1_G[i] + 2.0 * k2_G[i]
                 + 2.0 * k3_G[i] + k4_G[i]);

            r[i] += (dt_sim / 6.0) *
                (k1_r[i] + 2.0 * k2_r[i]
                 + 2.0 * k3_r[i] + k4_r[i]);
        }

        // SAVE DATA
        if (step % save_every == 0 || step == n_steps) {
            save_frame(step * dt_sim);
        }

        // PROGRESS BAR
        int progress = static_cast<int>(
            100.0 * step / n_steps
        );

        if (step % std::max(1, n_steps / 100) == 0
            || step == n_steps) {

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

    // F. EXECUTION TIME
    auto end_time = std::chrono::high_resolution_clock::now();

    double elapsed_seconds =
        std::chrono::duration<double>(
            end_time - start_time
        ).count();

    std::cout << "\nExecution time: "
              << elapsed_seconds << " seconds ("
              << elapsed_seconds / 60.0 << " minutes)"
              << std::endl;

    // G. METADATA
    std::ofstream fmeta("output/metadata.txt");

    fmeta << grid.N << "\n"
          << grid.L << "\n"
          << n_saved << "\n"
          << beta << "\n";

    fmeta.close();

    std::cout << "Simulation completed successfully. "
              << "Frames saved: " << n_saved << std::endl;
}

#endif
