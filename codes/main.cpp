#include "functions.hpp"

int main() {

    // Physical & Grid parameters
    double L = 840.0;
    int N = 256;

    // Initial area fractions
    double phi_G = 0.20;
    double phi_r = 0.20;

    double beta = 2.14;

    // Time integration settings
    double dt_sim = 0.01;
    double t_final = 50.0;
    int save_every = 50;

    std::cout << "Starting simulation with parameters:" << std::endl;
    std::cout << "phi_G = " << phi_G << ", phi_r = " << phi_r << ", beta = " << beta << ", dt = " << dt_sim << ", t_final = " << t_final << std::endl;

    // Initialize FFTW with threading support
    if (!fftw_init_threads()) {
        std::cerr << "Error initializing FFTW threads\n";
        return 1;
    }
    fftw_plan_with_nthreads(4);

    std::cout << "1. Setting up grid and spectral operators..." << std::endl;
    Grid2D grid = setup_grid(L, N);

    std::cout << "2. Initializing density fields (G and r)..." << std::endl;
    Fields2D fields = initialize_fields(phi_G, phi_r, grid);

    std::cout << "3. Running pseudo-spectral RK4 time evolution..." << std::endl;
    run_simulation(dt_sim, t_final, save_every, fields, beta, grid);

    // Clean up FFTW plans and threads
    fftw_destroy_plan(grid.plan_forward);
    fftw_destroy_plan(grid.plan_backward);
    fftw_cleanup_threads();

    return 0;
}