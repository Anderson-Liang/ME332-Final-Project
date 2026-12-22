#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <locale>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>

#include <gz/common/Console.hh>
#include <gz/math/Pose3.hh>
#include <gz/msgs/stringmsg.pb.h>
#include <gz/plugin/Register.hh>
#include <gz/sim/EntityComponentManager.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/sim/components/Collision.hh>
#include <gz/sim/components/ContactSensorData.hh>
#include <gz/sim/components/DetachableJoint.hh>
#include <gz/sim/components/Model.hh>
#include <gz/sim/components/Name.hh>
#include <gz/sim/components/ParentEntity.hh>
#include <gz/sim/components/ParentLinkName.hh>
#include <gz/transport/Node.hh>
#include <sdf/Element.hh>

#include "grasp_policy.hpp"

namespace me332
{
using gz::sim::Entity;
using gz::sim::EntityComponentManager;
using gz::sim::kNullEntity;
using gz::sim::UpdateInfo;
namespace components = gz::sim::components;
using namespace std::chrono_literals;

class GraspSystem : public gz::sim::System,
                    public gz::sim::ISystemConfigure,
                    public gz::sim::ISystemPreUpdate,
                    public gz::sim::ISystemPostUpdate
{
public:
  void Configure(
    const Entity &entity, const std::shared_ptr<const sdf::Element> &sdf,
    EntityComponentManager &ecm, gz::sim::EventManager &) override
  {
    const gz::sim::Model model(entity);
    const auto mountJointName = sdf->Get<std::string>("mount_joint", "arm_yaw_joint").first;
    const auto mountJoint = model.JointByName(ecm, mountJointName);
    const auto parent = ecm.Component<components::ParentLinkName>(mountJoint);
    if (parent) {
      base = model.LinkByName(ecm, parent->Data());
    }
    robot = entity;
    palm = model.LinkByName(ecm, "me332_palm_link");
    leftPad = PadCollision(model, ecm, "me332_left_finger_link");
    rightPad = PadCollision(model, ecm, "me332_right_finger_link");
    if (base == kNullEntity || palm == kNullEntity ||
        leftPad == kNullEntity || rightPad == kNullEntity) {
      gzerr << "[ME332] Missing arm links, mount joint or finger pad collisions\n";
      return;
    }

    // The physics system populates contacts for registered collision entities.
    ecm.CreateComponent(leftPad, components::ContactSensorData());
    ecm.CreateComponent(rightPad, components::ContactSensorData());
    observations = transport.Advertise<gz::msgs::StringMsg>("/me332/arm/observations");
    transport.Subscribe("/me332/arm/grasp_command", &GraspSystem::OnCommand, this);
    configured = true;
  }

  void PreUpdate(const UpdateInfo &info, EntityComponentManager &ecm) override
  {
    if (!configured || info.paused) {
      return;
    }
    std::string request;
    {
      std::lock_guard<std::mutex> guard(commandMutex);
      request.swap(pendingCommand);
    }
    if (request == "release" && joint != kNullEntity) {
      ecm.RequestRemoveEntity(joint);
      joint = kNullEntity;
      held.clear();
      return;
    }

    const std::string prefix("hold:");
    if (joint != kNullEntity || request.compare(0, prefix.size(), prefix) != 0) {
      return;
    }
    const auto name = request.substr(prefix.size());
    for (const auto *cube : CubeNames) {
      if (name != cube) {
        continue;
      }
      const auto link = CubeLink(ecm, name);
      if (link != kNullEntity && BetweenPads(ecm, link, name)) {
        // Create the same physics constraint used by Harmonic DetachableJoint.
        // The existing relative pose is retained by the physics system.
        joint = ecm.CreateEntity();
        ecm.CreateComponent(joint, components::DetachableJoint({palm, link, "fixed"}));
        held = name;
      }
      return;
    }
  }

  void PostUpdate(const UpdateInfo &info, const EntityComponentManager &ecm) override
  {
    if (!configured || info.paused) {
      return;
    }
    if (info.simTime >= last && info.simTime - last < 50ms) {
      return;
    }
    last = info.simTime;

    std::ostringstream data;
    data.imbue(std::locale::classic());
    data << std::setprecision(10) << (held.empty() ? "empty" : held);
    AddPose(data, "arm_base", gz::sim::worldPose(base, ecm));
    AddPose(data, "palm", gz::sim::worldPose(palm, ecm));
    for (const auto *cube : CubeNames) {
      const auto link = CubeLink(ecm, cube);
      if (link != kNullEntity) {
        AddPose(data, cube, gz::sim::worldPose(link, ecm));
      }
    }
    gz::msgs::StringMsg msg;
    msg.set_data(data.str());
    observations.Publish(msg);
  }

private:
  static const std::array<const char *, 15> CubeNames;

  static Entity PadCollision(
    const gz::sim::Model &model, const EntityComponentManager &ecm, const std::string &name)
  {
    const auto link = model.LinkByName(ecm, name);
    if (link == kNullEntity) {
      return kNullEntity;
    }
    return ecm.EntityByComponents(components::Collision(), components::ParentEntity(link));
  }

  Entity CubeLink(const EntityComponentManager &ecm, const std::string &name) const
  {
    // For a model inserted by the create service, Configure runs before the
    // entity creator reparents the model to the world.
    const auto world = gz::sim::worldEntity(robot, ecm);
    const auto entity = ecm.EntityByComponents(
      components::Model(), components::ParentEntity(world), components::Name(name));
    if (entity == kNullEntity) {
      return kNullEntity;
    }
    const auto model = gz::sim::Model(entity);
    const auto cube = model.LinkByName(ecm, "cube_link");
    return cube != kNullEntity ? cube : model.LinkByName(ecm, "link");
  }

  static bool Touching(const EntityComponentManager &ecm, const Entity pad, const Entity cubeLink)
  {
    const auto contacts = ecm.Component<components::ContactSensorData>(pad);
    if (!contacts) {
      return false;
    }
    for (const auto &contact : contacts->Data().contact()) {
      const auto a = contact.collision1().id();
      const auto b = contact.collision2().id();
      if ((a == pad && ecm.ParentEntity(b) == cubeLink) ||
          (b == pad && ecm.ParentEntity(a) == cubeLink)) {
        return true;
      }
    }
    return false;
  }

  bool BetweenPads(const EntityComponentManager &ecm, const Entity link,
                   const std::string &name) const
  {
    const auto tool = gz::sim::worldPose(palm, ecm);
    const auto point = tool.Rot().RotateVectorReverse(
      gz::sim::worldPose(link, ecm).Pos() - tool.Pos());
    return canAttach(name, point.X(), point.Y(), point.Z(),
                     gz::sim::worldPose(link, ecm).Pos().Z(),
                     tool.Rot().RotateVector(gz::math::Vector3d::UnitX).Z(),
                     Touching(ecm, leftPad, link), Touching(ecm, rightPad, link));
  }

  static void AddPose(std::ostream &out, const std::string &name, const gz::math::Pose3d &pose)
  {
    const auto &pos = pose.Pos();
    const auto &rot = pose.Rot();
    out << ' ' << name << ' ' << pos.X() << ' ' << pos.Y() << ' ' << pos.Z()
        << ' ' << rot.X() << ' ' << rot.Y() << ' ' << rot.Z() << ' ' << rot.W();
  }

  void OnCommand(const gz::msgs::StringMsg &msg)
  {
    std::lock_guard<std::mutex> guard(commandMutex);
    pendingCommand = msg.data();
  }

  std::mutex commandMutex;
  std::string pendingCommand;
  gz::transport::Node transport;
  gz::transport::Node::Publisher observations;
  std::string held;
  Entity robot{kNullEntity};
  Entity base{kNullEntity};
  Entity palm{kNullEntity};
  Entity leftPad{kNullEntity};
  Entity rightPad{kNullEntity};
  Entity joint{kNullEntity};
  std::chrono::steady_clock::duration last{};
  bool configured{false};
};

const std::array<const char *, 15> GraspSystem::CubeNames{
  "me332_red_cube", "me332_green_cube", "me332_blue_cube",
  "start_red_ball", "start_green_ball", "start_blue_ball",
  "target_red_ball", "target_green_cyl", "target_blue_cube",
  "me332_red_cube_east", "me332_green_cube_east", "me332_blue_cube_east",
  "me332_red_cube_west", "me332_green_cube_west", "me332_blue_cube_west"};
}

GZ_ADD_PLUGIN(me332::GraspSystem, gz::sim::System,
  me332::GraspSystem::ISystemConfigure,
  me332::GraspSystem::ISystemPreUpdate,
  me332::GraspSystem::ISystemPostUpdate)
GZ_ADD_PLUGIN_ALIAS(me332::GraspSystem, "me332::GraspSystem")
