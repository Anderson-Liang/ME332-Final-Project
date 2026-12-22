#pragma once

#include <cmath>
#include <string_view>

namespace me332
{
inline bool canAttach(std::string_view name, double x, double y, double z,
                      double worldZ, double axisZ, bool left, bool right)
{
  if (!(x > 0.072 && x < 0.124 && std::abs(y) < 0.024 && std::abs(z) < 0.034)) {
    return false;
  }
  if (name == "target_green_cyl") {
    // The Python pickup first verifies a friction-only lift and retention.
    // Do not enable this constraint for a cylinder resting on the floor.
    return worldZ >= 0.125 && std::abs(axisZ) < 0.15 && (left || right);
  }
  return left && right;
}
}
