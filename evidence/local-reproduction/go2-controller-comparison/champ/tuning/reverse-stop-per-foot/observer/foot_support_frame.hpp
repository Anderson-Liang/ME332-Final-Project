#pragma once

#include <array>
#include <cmath>
#include <optional>

#include <gz/math/Quaternion.hh>
#include <gz/math/Vector3.hh>

namespace me332
{

struct FootSupportReading
{
  gz::math::Quaterniond world_from_joint;
  gz::math::Vector3d force_in_joint;
  double collision_center_world_z;
  double collision_radius;
};

inline std::optional<std::array<double, 9>> footSupportFrame(
  double sim_time_s, const std::array<FootSupportReading, 4> &feet)
{
  if (!std::isfinite(sim_time_s) || sim_time_s < 0.0) {
    return std::nullopt;
  }

  std::array<double, 9> frame{};
  frame[0] = sim_time_s;
  for (std::size_t index = 0; index < feet.size(); ++index) {
    const auto &foot = feet[index];
    // The fixed-joint reaction acts opposite to the upward ground load.
    const double force_z = -foot.world_from_joint.RotateVector(foot.force_in_joint).Z();
    const double sole_z = foot.collision_center_world_z - foot.collision_radius;
    if (!std::isfinite(force_z) || !std::isfinite(sole_z) || foot.collision_radius <= 0.0) {
      return std::nullopt;
    }
    frame[1 + index] = force_z;
    frame[5 + index] = sole_z;
  }
  return frame;
}

}  // namespace me332
