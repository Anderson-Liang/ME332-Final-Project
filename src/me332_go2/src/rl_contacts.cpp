// Optional observer for the isolated stairs benchmark. No actuator, pose or wrench commands.
#include <array>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <gz/common/Console.hh>
#include <gz/plugin/Register.hh>
#include <gz/sim/Link.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/components/ContactSensorData.hh>
#include <gz/sim/components/Name.hh>
#include <gz/sim/components/ParentEntity.hh>

namespace me332
{
namespace sim = gz::sim;
namespace comp = sim::components;
class RLContacts final : public sim::System, public sim::ISystemConfigure, public sim::ISystemPostUpdate
{
  std::map<sim::Entity, std::string> collisions;
  std::ofstream out;

public:
  void Configure(const sim::Entity &entity, const std::shared_ptr<const sdf::Element> &,
                 sim::EntityComponentManager &ecm, sim::EventManager &) override
  {
    const char *dir = std::getenv("ME332_RL_TRACE_DIR");
    if (!dir || !*dir) return;
    out.open(std::string(dir) + "/contacts.csv");
    out << "sim_ns,FR,FL,RR,RL,other\n";
    for (const auto id : sim::Model(entity).Links(ecm)) {
      const sim::Link link(id);
      for (const auto col : link.Collisions(ecm)) {
        collisions.emplace(col, link.Name(ecm).value_or("unnamed"));
        if (!ecm.Component<comp::ContactSensorData>(col))
          ecm.CreateComponent(col, comp::ContactSensorData());
      }
    }
    gzmsg << "RL contact observer monitoring " << collisions.size() << " collisions\n";
  }

  void PostUpdate(const sim::UpdateInfo &info, const sim::EntityComponentManager &ecm) override
  {
    if (!out.is_open() || info.paused) return;
    std::array<std::string, 5> surfaces;
    for (const auto &[col, part] : collisions) {
      const auto *data = ecm.Component<comp::ContactSensorData>(col);
      if (!data) continue;
      for (const auto &pair : data->Data().contact()) {
        const auto other = pair.collision1().id() == col ?
            pair.collision2().id() : pair.collision1().id();
        const auto *parent = ecm.Component<comp::ParentEntity>(other);
        if (!parent) continue;
        const auto *name = ecm.Component<comp::Name>(parent->Data());
        if (!name) continue;
        int idx = part == "FR_foot" ? 0 : part == "FL_foot" ? 1 :
                  part == "RR_foot" ? 2 : part == "RL_foot" ? 3 : 4;
        if (!surfaces[idx].empty()) surfaces[idx] += "|";
        if (idx == 4) surfaces[idx] += part + "@";
        surfaces[idx] += name->Data();
      }
    }
    out << std::chrono::duration_cast<std::chrono::nanoseconds>(info.simTime).count();
    for (const auto &s : surfaces) out << ',' << s;
    out << '\n';
    if (info.iterations % 100 == 0) out.flush();
  }
};
}  // namespace me332

GZ_ADD_PLUGIN(me332::RLContacts, gz::sim::System,
              gz::sim::ISystemConfigure, gz::sim::ISystemPostUpdate)
