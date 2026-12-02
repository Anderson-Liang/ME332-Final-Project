#include <algorithm>
#include <cmath>

#include <gz/common/Console.hh>
#include <gz/math/Vector3.hh>
#include <gz/plugin/Register.hh>
#include <gz/sim/Link.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <sdf/Element.hh>

namespace me332
{
class BalanceAssist final
    : public gz::sim::System,
      public gz::sim::ISystemConfigure,
      public gz::sim::ISystemPreUpdate
{
public:
  void Configure(const gz::sim::Entity & entity,
                 const std::shared_ptr<const sdf::Element> & parameters,
                 gz::sim::EntityComponentManager & ecm,
                 gz::sim::EventManager &) override
  {
    const gz::sim::Model model(entity);
    if (!model.Valid(ecm)) {
      gzerr << "[ME332 balance assist] Expected a Gazebo model." << std::endl;
      return;
    }
    auto body = model.LinkByName(ecm, "trunk");
    if (body == gz::sim::kNullEntity) {
      // SDFormat may fold the fixed trunk joint into the model's canonical link.
      body = model.CanonicalLink(ecm);
    }
    trunk_ = gz::sim::Link(body);
    if (!trunk_.Valid(ecm)) {
      gzerr << "[ME332 balance assist] Could not resolve the model's body link." << std::endl;
      return;
    }
    trunk_.EnableVelocityChecks(ecm);
    holdHeading_ = parameters && parameters->Get<bool>("hold_heading", false).first;
    dampLateralMotion_ = parameters && parameters->Get<bool>("lateral_damping", false).first;
    dampForwardMotion_ = parameters && parameters->Get<bool>("longitudinal_damping", false).first;
    if (dampForwardMotion_) {
      forwardDampingStartX_ = parameters->Get<double>("longitudinal_damping_start_x", 0.0).first;
    }
    gzmsg << "[ME332 balance assist] ACTIVE (Gazebo only) on "
          << trunk_.Name(ecm).value_or("body")
          << ": roll/pitch torque cap " << kMaxTorqueNm << " N m."
          << std::endl;
    if (holdHeading_) {
      gzmsg << "[ME332 balance assist] Stair heading torque cap " << kMaxYawTorqueNm
            << " N m around world +x heading." << std::endl;
    }
    if (dampLateralMotion_) {
      gzmsg << "[ME332 balance assist] Stair lateral damping cap " << kMaxLateralForceN
            << " N along world y." << std::endl;
    }
    if (dampForwardMotion_) {
      gzmsg << "[ME332 balance assist] Stair longitudinal damping cap " << kMaxForwardForceN
            << " N above " << kForwardDeadbandMps << " m/s for world x >= "
            << forwardDampingStartX_ << " m." << std::endl;
    }
  }

  void PreUpdate(const gz::sim::UpdateInfo & info,
                 gz::sim::EntityComponentManager & ecm) override
  {
    if (info.paused || !trunk_.Valid(ecm)) {
      return;
    }
    const auto velocity = trunk_.WorldAngularVelocity(ecm);
    if (!velocity || !velocity->IsFinite()) {
      return;
    }
    const auto pose = gz::sim::worldPose(trunk_.Entity(), ecm);
    const auto up = pose.Rot().RotateVector(gz::math::Vector3d::UnitZ);
    if (!up.IsFinite()) {
      return;
    }
    // The shortest correction maps body-up to world-up in the horizontal plane.
    const auto tilt = up.Cross(gz::math::Vector3d::UnitZ);
    const double sinTilt = tilt.Length();
    const double angle = std::atan2(sinTilt, up.Z());
    gz::math::Vector3d torque(-kDamping * velocity->X(), -kDamping * velocity->Y(), 0.0);
    if (sinTilt > 1e-6) {
      torque += tilt * (kRestoring * angle / sinTilt);
    }
    const double magnitude = torque.Length();
    if (magnitude > kMaxTorqueNm) {
      torque *= kMaxTorqueNm / magnitude;
    }
    if (holdHeading_) {
      const auto forward = pose.Rot().RotateVector(gz::math::Vector3d::UnitX);
      if (std::hypot(forward.X(), forward.Y()) > 1e-6) {
        const double yaw = std::atan2(forward.Y(), forward.X());
        torque.Z(std::clamp(-kYawRestoring * yaw - kYawDamping * velocity->Z(),
                            -kMaxYawTorqueNm, kMaxYawTorqueNm));
      }
    }
    gz::math::Vector3d force = gz::math::Vector3d::Zero;
    const bool applyForwardDamping = dampForwardMotion_ && pose.Pos().X() >= forwardDampingStartX_;
    if (dampLateralMotion_ || applyForwardDamping) {
      const auto linear = trunk_.WorldLinearVelocity(ecm);
      if (linear && linear->IsFinite()) {
        // Both forces oppose motion and only remove energy from the system.
        if (dampLateralMotion_) {
          force.Y(std::clamp(-kLateralDamping * linear->Y(), -kMaxLateralForceN, kMaxLateralForceN));
        }
        if (applyForwardDamping) {
          const double speed = std::max(0.0, std::abs(linear->X()) - kForwardDeadbandMps);
          const double forceMagnitude = std::min(kForwardDamping * speed, kMaxForwardForceN);
          force.X(-std::copysign(forceMagnitude, linear->X()));
        }
      }
    }
    trunk_.AddWorldWrench(ecm, force, torque);
  }

private:
  static constexpr double kRestoring = 65.0;  // N m/rad
  static constexpr double kDamping = 7.0;     // N m/(rad/s)
  static constexpr double kMaxTorqueNm = 35.0;
  static constexpr double kYawRestoring = 36.0;
  static constexpr double kYawDamping = 8.0;
  static constexpr double kMaxYawTorqueNm = 18.0;
  static constexpr double kLateralDamping = 110.0;  // N/(m/s)
  static constexpr double kMaxLateralForceN = 55.0;
  static constexpr double kForwardDamping = 180.0;  // N/(m/s)
  static constexpr double kForwardDeadbandMps = 0.10;
  static constexpr double kMaxForwardForceN = 70.0;
  bool holdHeading_ = false;
  bool dampLateralMotion_ = false;
  bool dampForwardMotion_ = false;
  double forwardDampingStartX_ = 0.0;
  gz::sim::Link trunk_{gz::sim::kNullEntity};
};
}  // namespace me332

GZ_ADD_PLUGIN(me332::BalanceAssist, gz::sim::System,
              gz::sim::ISystemConfigure, gz::sim::ISystemPreUpdate)
