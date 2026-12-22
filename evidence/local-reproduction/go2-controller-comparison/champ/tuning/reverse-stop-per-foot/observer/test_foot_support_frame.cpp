#include "foot_support_frame.hpp"

#include <cmath>
#include <iostream>
#include <limits>

int main()
{
  constexpr double half_pi = 1.5707963267948966;
  using me332::FootSupportReading;
  std::array<FootSupportReading, 4> feet{{
    {{0.0, 0.0, 0.0}, {0.0, 0.0, -31.0}, 0.019, 0.020},
    {{0.0, half_pi, 0.0}, {42.0, 0.0, 0.0}, 0.020, 0.020},
    {{half_pi, 0.0, 0.0}, {0.0, -53.0, 0.0}, 0.026, 0.020},
    {{0.0, 0.0, 0.0}, {0.0, 0.0, 2.0}, 0.032, 0.020},
  }};
  const auto frame = me332::footSupportFrame(9.626, feet);
  const std::array<double, 9> expected{9.626, 31.0, 42.0, 53.0, -2.0, -0.001, 0.0, 0.006, 0.012};
  if (!frame) {
    std::cerr << "A complete finite frame was rejected\n";
    return 1;
  }
  for (std::size_t index = 0; index < expected.size(); ++index) {
    if (std::abs((*frame)[index] - expected[index]) > 1e-8) {
      std::cerr << "Wrong wire value at index " << index << ": " << (*frame)[index] << '\n';
      return 1;
    }
  }

  feet[3].collision_center_world_z = std::numeric_limits<double>::quiet_NaN();
  if (me332::footSupportFrame(9.626, feet)) {
    std::cerr << "A nonfinite foot clearance was accepted\n";
    return 1;
  }
  return 0;
}
