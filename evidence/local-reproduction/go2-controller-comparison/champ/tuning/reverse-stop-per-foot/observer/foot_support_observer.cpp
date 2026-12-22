#include "foot_support_frame.hpp"

#include <array>
#include <chrono>
#include <memory>
#include <optional>
#include <string>

#include <gz/plugin/Register.hh>
#include <gz/sim/Link.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/sim/World.hh>
#include <gz/sim/components/Geometry.hh>
#include <gz/sim/components/JointTransmittedWrench.hh>
#include <gz/sim/components/Pose.hh>
#include <rclcpp/rclcpp.hpp>
#include <sdf/Sphere.hh>
#include <std_msgs/msg/float64_multi_array.hpp>

namespace me332
{

class FootSupportObserver :
  public gz::sim::System,
  public gz::sim::ISystemConfigure,
  public gz::sim::ISystemPostUpdate
{
  using SupportMessage = std_msgs::msg::Float64MultiArray;

public:
  void Configure(
    const gz::sim::Entity &world, const std::shared_ptr<const sdf::Element> &,
    gz::sim::EntityComponentManager &, gz::sim::EventManager &) override
  {
    world_ = world;
    context_ = std::make_shared<rclcpp::Context>();
    context_->init(0, nullptr);
    rclcpp::NodeOptions options;
    options.context(context_).start_parameter_services(false)
      .start_parameter_event_publisher(false).enable_rosout(false);
    node_ = std::make_shared<rclcpp::Node>("champ_foot_support_observer", options);
    publisher_ = node_->create_publisher<SupportMessage>(
      "/champ_experiment/foot_support", rclcpp::SensorDataQoS().keep_last(1));
  }

  void PostUpdate(
    const gz::sim::UpdateInfo &info, const gz::sim::EntityComponentManager &ecm) override
  {
    if (info.paused || !publisher_) {
      return;
    }
    const auto sample_slot = info.simTime / std::chrono::milliseconds(5);
    if (last_slot_ && sample_slot == *last_slot_) {
      return;
    }
    last_slot_ = sample_slot;

    if (!ecm.HasEntity(model_) && !discoverFeet(ecm)) {
      return;
    }

    std::array<FootSupportReading, 4> readings{};
    for (std::size_t index = 0; index < feet_.size(); ++index) {
      const auto &foot = feet_[index];
      const auto *wrench = ecm.Component<gz::sim::components::JointTransmittedWrench>(foot.joint);
      const auto *joint_pose = ecm.Component<gz::sim::components::Pose>(foot.joint);
      if (!wrench || !joint_pose || !wrench->Data().has_force() ||
        !ecm.Component<gz::sim::components::Pose>(foot.link) ||
        !ecm.Component<gz::sim::components::Pose>(foot.collision))
      {
        return;
      }

      const auto foot_pose = gz::sim::worldPose(foot.link, ecm);
      const auto &force = wrench->Data().force();
      readings[index] = {
        foot_pose.Rot() * joint_pose->Data().Rot(),
        {force.x(), force.y(), force.z()},
        gz::sim::worldPose(foot.collision, ecm).Pos().Z(),
        foot.radius,
      };
    }
    if (const auto frame = footSupportFrame(std::chrono::duration<double>(info.simTime).count(), readings)) {
      message_.data.assign(frame->begin(), frame->end());
      publisher_->publish(message_);
    }
  }

private:
  struct Foot
  {
    gz::sim::Entity joint = gz::sim::kNullEntity;
    gz::sim::Entity link = gz::sim::kNullEntity;
    gz::sim::Entity collision = gz::sim::kNullEntity;
    double radius = 0.0;
  };

  bool discoverFeet(const gz::sim::EntityComponentManager &ecm)
  {
    const auto model_entity = gz::sim::World(world_).ModelByName(ecm, "me332_go2");
    if (model_entity == gz::sim::kNullEntity) {
      return false;
    }
    const gz::sim::Model model(model_entity);
    std::array<Foot, 4> feet{};
    const std::array<std::string, 4> leg_names{"FL", "FR", "RL", "RR"};
    for (std::size_t index = 0; index < feet.size(); ++index) {
      auto &foot = feet[index];
      const auto &leg = leg_names[index];
      foot.joint = model.JointByName(ecm, leg + "_foot_fixed");
      foot.link = model.LinkByName(ecm, leg + "_foot");
      if (foot.joint == gz::sim::kNullEntity || foot.link == gz::sim::kNullEntity) {
        return false;
      }

      for (const auto collision : gz::sim::Link(foot.link).Collisions(ecm)) {
        const auto *geometry = ecm.Component<gz::sim::components::Geometry>(collision);
        const auto *sphere = geometry ? geometry->Data().SphereShape() : nullptr;
        if (sphere) {
          if (foot.collision != gz::sim::kNullEntity) {
            return false;
          }
          foot.collision = collision;
          foot.radius = sphere->Radius();
        }
      }
      if (foot.collision == gz::sim::kNullEntity) {
        return false;
      }
    }
    feet_ = feet;
    model_ = model_entity;
    RCLCPP_INFO(node_->get_logger(), "Found four fixed foot joints and sole collisions in me332_go2");
    return true;
  }

  gz::sim::Entity world_ = gz::sim::kNullEntity;
  gz::sim::Entity model_ = gz::sim::kNullEntity;
  std::array<Foot, 4> feet_{};
  std::optional<std::chrono::steady_clock::duration::rep> last_slot_;
  std::shared_ptr<rclcpp::Context> context_;
  std::shared_ptr<rclcpp::Node> node_;
  rclcpp::Publisher<SupportMessage>::SharedPtr publisher_;
  SupportMessage message_;
};

}  // namespace me332

GZ_ADD_PLUGIN(
  me332::FootSupportObserver, gz::sim::System,
  gz::sim::ISystemConfigure, gz::sim::ISystemPostUpdate)
GZ_ADD_PLUGIN_ALIAS(me332::FootSupportObserver, "me332::FootSupportObserver")
