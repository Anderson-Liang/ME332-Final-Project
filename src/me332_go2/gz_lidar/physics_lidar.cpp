#include <chrono>
#include <cmath>
#include <limits>

#include <gz/common/Console.hh>
#include <gz/math/Vector3.hh>
#include <gz/msgs/laserscan.pb.h>
#include <gz/plugin/Register.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/components/RaycastData.hh>
#include <gz/transport/Node.hh>

namespace me332
{
/// Publish live DART collision-ray distances without a rendering context.
class PhysicsLidar final : public gz::sim::System,
                           public gz::sim::ISystemConfigure,
                           public gz::sim::ISystemPreUpdate,
                           public gz::sim::ISystemPostUpdate
{
  using RaycastData = gz::sim::components::RaycastData;

public:
  void Configure(const gz::sim::Entity & entity,
                 const std::shared_ptr<const sdf::Element> &,
                 gz::sim::EntityComponentManager & ecm,
                 gz::sim::EventManager &) override
  {
    gz::sim::Model model(entity);
    if (!model.Valid(ecm)) {
      gzerr << "[ME332 physics lidar] Expected a Gazebo model.\n";
      return;
    }
    body_ = model.CanonicalLink(ecm);
    if (body_ == gz::sim::kNullEntity) {
      gzerr << "[ME332 physics lidar] Missing canonical link.\n";
      return;
    }

    rays_.rays.reserve(kBeams);
    for (unsigned int index = 0; index < kBeams; ++index) {
      const double angle = -kPi + kAngleStep * index;
      const gz::math::Vector3d direction(std::cos(angle), std::sin(angle), 0.0);
      rays_.rays.push_back({kMount, kMount + kRangeMax * direction});
    }
    scans_ = transport_.Advertise<gz::msgs::LaserScan>("/me332/lidar/scan");
    if (!scans_.Valid()) {
      gzerr << "[ME332 physics lidar] Could not advertise /me332/lidar/scan.\n";
      body_ = gz::sim::kNullEntity;
    }
  }

  void PreUpdate(const gz::sim::UpdateInfo & info,
                 gz::sim::EntityComponentManager & ecm) override
  {
    if (body_ == gz::sim::kNullEntity) {
      return;
    }
    if (removeRequest_) {
      ecm.RemoveComponent<RaycastData>(body_);
      removeRequest_ = false;
    }
    if (info.paused || pendingRequest_ || info.simTime < nextScan_) {
      return;
    }
    ecm.CreateComponent(body_, RaycastData(rays_));
    pendingRequest_ = true;
    requestedAt_ = info.simTime;
    nextScan_ = info.simTime + kPeriod;
  }

  void PostUpdate(const gz::sim::UpdateInfo & info,
                  const gz::sim::EntityComponentManager & ecm) override
  {
    if (!pendingRequest_) {
      return;
    }
    const auto * request = ecm.Component<RaycastData>(body_);
    if (!request || request->Data().results.size() != kBeams) {
      if (info.simTime - requestedAt_ >= kPeriod) {
        gzerr << "[ME332 physics lidar] DART did not return " << kBeams << " rays.\n";
        pendingRequest_ = false;
        removeRequest_ = true;
      }
      return;
    }

    gz::msgs::LaserScan message;
    message.set_frame("me332_lidar");
    auto * header = message.mutable_header();
    auto * frame = header->add_data();
    frame->set_key("frame_id");
    frame->add_value("me332_lidar");
    const auto sec = std::chrono::duration_cast<std::chrono::seconds>(info.simTime);
    const auto nsec = std::chrono::duration_cast<std::chrono::nanoseconds>(info.simTime - sec);
    header->mutable_stamp()->set_sec(sec.count());
    header->mutable_stamp()->set_nsec(nsec.count());
    message.set_angle_min(-kPi);
    message.set_angle_max(kPi);
    message.set_angle_step(kAngleStep);
    message.set_range_min(kRangeMin);
    message.set_range_max(kRangeMax);
    message.set_count(kBeams);
    message.set_vertical_count(1);
    message.mutable_ranges()->Reserve(kBeams);
    constexpr auto infinity = std::numeric_limits<double>::infinity();
    for (const auto & result : request->Data().results) {
      const double range = kRangeMax * result.fraction;
      message.add_ranges(range >= kRangeMin && range < kRangeMax ? range : infinity);
    }
    scans_.Publish(message);
    pendingRequest_ = false;
    removeRequest_ = true;
  }

private:
  static constexpr unsigned int kBeams = 720;
  static constexpr double kPi = 3.14159265358979323846;
  static constexpr double kAngleStep = 2 * kPi / (kBeams - 1);
  static constexpr double kRangeMin = 0.06;
  static constexpr double kRangeMax = 8.0;
  static constexpr auto kPeriod = std::chrono::milliseconds(100);
  const gz::math::Vector3d kMount{-0.08, 0.06, 0.11};
  gz::sim::Entity body_{gz::sim::kNullEntity};
  gz::transport::Node transport_;
  gz::transport::Node::Publisher scans_;
  gz::sim::components::RaycastDataInfo rays_;
  std::chrono::steady_clock::duration nextScan_{};
  std::chrono::steady_clock::duration requestedAt_{};
  bool pendingRequest_{false};
  bool removeRequest_{false};
};
}

GZ_ADD_PLUGIN(me332::PhysicsLidar, gz::sim::System,
              gz::sim::ISystemConfigure, gz::sim::ISystemPreUpdate, gz::sim::ISystemPostUpdate)
GZ_ADD_PLUGIN_ALIAS(me332::PhysicsLidar, "me332::PhysicsLidar")
