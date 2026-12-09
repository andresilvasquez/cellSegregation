#include "functions.hpp"

int main() {
    // Physical & Grid parameters (~200 cells per species)
    double L = 840.0;             // Domain size [μm] (~28x28 cell diameters)
    int N = 256;                  // Grid resolution (256 x 256)

    // Initial area fractions (set to 0.0 to test unmixed control states)
    double phi_green = 0.20;
    double phi_red = 0.20;
    double beta = 2.15;           // Cooperativity exponent

    // Time integration settings
    double dt_sim = 0.1;          // Time step [min]
    double t_final = 500.0;       // Total simulation time [min]
    int save_every = 50;         // Save every n frames
    

    std::cout << "1. Setting up grid and spectral operators..." << std::endl;
    Grid2D grid = setup_grid(L, N);

    std::cout << "2. Initializing density fields (1D continuous memory)..." << std::endl;
    Fields2D fields = initialize_fields(phi_green, phi_red, grid);

    std::cout << "3. Running pseudo-spectral RK4 time evolution..." << std::endl;
    run_simulation(dt_sim, t_final, save_every, fields, beta, grid);

    // Clean up FFTW plans
    fftw_destroy_plan(grid.plan_forward);
    fftw_destroy_plan(grid.plan_backward);

    return 0;
}
