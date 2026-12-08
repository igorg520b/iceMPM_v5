// Point positions for the slide illustrations, sampled with the project's own
// poisson_disk_sampling.h and the preparer's radius rule (5 points per cell).
// Usage: poisson_points <cells_x> <cells_y> <seed>   -> "x,y" per line, in cell units
#include "../simulation/data_manager/poisson_disk_sampling.h"
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    const float nx = std::atof(argv[1]), ny = std::atof(argv[2]);
    const std::uint32_t seed = std::atoi(argv[3]);
    constexpr float magic_constant = 0.6f, points_per_cell = 5.0f;
    const float radius = std::sqrt(magic_constant / points_per_cell);
    const std::array<float, 2> x_min{0, 0}, x_max{nx, ny};
    for (const auto& p : thinks::PoissonDiskSampling(radius, x_min, x_max, 30, seed))
        std::printf("%.4f,%.4f\n", p[0], p[1]);
}
