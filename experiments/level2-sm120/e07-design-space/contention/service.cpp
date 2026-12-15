// E7 service policy. Only the scheduler owns admission and request state.
#include "sm120/model/runtime/prefill.hpp"

#include <fstream>
#include <iostream>
#include <string>

namespace {
using namespace andante::sm120::prefill;

struct Impact {
  std::ifstream phases;
  bool ideal;
  double attention_loss, extra_per_key_cycle;
  ServiceClock native, fixed, keys;
  std::vector<std::vector<double>> spans;
  std::vector<double> slope;
  std::vector<int> position, owners, starting;
  std::vector<Event> ended;
  int sites = 0, requests = 0;
  int starts = 0, aligned = 0;
  double key_rate = 0;

  // Wall times and integrals clipped to the scheduler's measured interval.
  double prep = 0, attention = 0, body_joint = 0, key_joint = 0;
  double multi = 0, above_reference = 0, key_sm = 0, joint_sm = 0;
  double extra_sm = 0, body_lost_sm = 0, attention_extra = 0;
  double pressure_prep = 0, pressure_attention = 0;

  explicit Impact(const char* file) : phases(file) {
    require(bool(phases >> ideal >> attention_loss >> extra_per_key_cycle));
    require(attention_loss >= 0 && attention_loss < 1 && extra_per_key_cycle >= 0 &&
            std::isfinite(extra_per_key_cycle) &&
            (!ideal || (attention_loss == 0 && extra_per_key_cycle == 0)));
  }

  void setup(const std::vector<Tile>& tiles, int batch) {
    position.resize(batch * tiles.size());
    owners.resize(batch);
    starting.resize(batch);
    for (auto& t : tiles) {
      // Alternating fixed, K, fixed, K, ... ending at the last frame.
      int n;
      require(bool(phases >> n) && n >= 2 && n <= 65536 && n % 2 == 0);
      spans.emplace_back(n);
      double total = 0;
      for (double& length : spans.back()) {
        require(bool(phases >> length) && length >= 1);
        total += length;
      }
      require(total == t.body);
      slope.push_back(t.ingress_bytes / t.body);
    }
    phases >> std::ws;
    require(phases.eof());
  }

  bool empty() const { return native.empty() && fixed.empty() && keys.empty(); }

  void push(Event e) {
    if (e.slot < 0 || e.count) return native.push(e);
    position[e.slot] = 0;
    e.due = spans[e.slot % spans.size()].front();
    fixed.push(e);
  }

  void retire(std::vector<Event>& events) {
    native.retire(events);
    std::fill(starting.begin(), starting.end(), 0);
    fixed.retire(ended);
    for (auto e : ended) {
      const auto tile = e.slot % spans.size();
      const auto request = e.slot / spans.size();
      if (!position[e.slot]) ++starting[request];
      if (++owners[request] == 1) ++requests;
      ++sites;
      key_rate += slope[tile];
      e.due = spans[tile][++position[e.slot]];
      keys.push(e);
    }
    keys.retire(ended);
    for (auto e : ended) {
      const auto tile = e.slot % spans.size();
      if (--owners[e.slot / spans.size()] == 0) --requests;
      key_rate -= slope[tile];
      if (--sites == 0) key_rate = 0;
      const auto next = ++position[e.slot];
      if (next == static_cast<int>(spans[tile].size())) {
        events.push_back(e);
      } else {
        e.due = spans[tile][next];
        fixed.push(e);
      }
    }
    std::sort(events.begin(), events.end(),
              [](const Event& a, const Event& b) { return a.slot < b.slot; });
  }

  Step step(const Load& load, double to_ack) {
    require(sites >= 0 && sites <= load.active);
    const bool joint = sites && load.computing;
    const double a = joint ? 1 / (1 - attention_loss * std::min(1., sites / 128.)) : 1;
    const double k = joint ? 1 + extra_per_key_cycle * load.computing / load.sms : 1;
    // v4 spreads each tile's bytes over its body. Only the part progressing
    // on the K clock changes its offer. Enforce capacity on the reduced rates.
    const double reads = load.reads - key_rate * (1 - 1 / k);
    double residual = load.pressure(reads, load.gathers / a);
    double native_scale = residual * a;
    if (ideal && load.computing) {
      residual = load.pressure(load.reads, 0);
      native_scale = load.pressure(0, load.gathers);
    }
    const double key_scale = residual * k;
    const double dt = std::min({to_ack, native.remaining(native_scale),
                                fixed.remaining(residual), keys.remaining(key_scale)});
    if (load.measured) {
      for (int n : starting) {
        starts += n;
        if (n == 128) aligned += n;
      }
      key_sm += dt * sites;
      body_lost_sm += dt * ((load.active - sites) * (1 - 1 / residual)
                            + sites * (1 - 1 / key_scale));
      if (load.preparing) {
        prep += dt;
        pressure_prep += dt * (1 - 1 / native_scale);
      }
      if (load.computing) {
        attention += dt;
        pressure_attention += dt * (1 - a / native_scale);
        if (load.active) body_joint += dt;
        if (joint) {
          key_joint += dt;
          joint_sm += dt * sites;
          if (requests > 1) multi += dt;
          if (sites > 128) above_reference += dt;
          // Gross excess at the realized residual link rate, before any
          // change in the schedule caused by removing the K penalty.
          extra_sm += dt * sites * (1 - 1 / k);
          attention_extra += dt * (a - 1) / native_scale;
        }
      }
    }
    native.advance(dt, native_scale);
    fixed.advance(dt, residual);
    keys.advance(dt, key_scale);
    return {dt, residual};
  }

  void write(std::ostream& out) const {
    out << std::setprecision(17)
        << "{\"prep\":" << prep << ",\"attention\":" << attention
        << ",\"body_joint\":" << body_joint << ",\"key_joint\":" << key_joint
        << ",\"starts\":" << starts << ",\"aligned\":" << aligned
        << ",\"multi\":" << multi << ",\"above_reference\":" << above_reference
        << ",\"key_sm\":" << key_sm << ",\"joint_sm\":" << joint_sm
        << ",\"extra_sm\":" << extra_sm << ",\"body_lost_sm\":" << body_lost_sm
        << ",\"attention_extra\":" << attention_extra
        << ",\"pressure_prep\":" << pressure_prep
        << ",\"pressure_attention\":" << pressure_attention << "}\n";
  }
};
}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 4 && std::string(argv[1]) == "prefill");
    Impact service(argv[2]);
    run(std::cin, std::cout, service);
    std::ofstream stats(argv[3]);
    service.write(stats);
    stats.close();
    require(bool(stats));
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 2;
  }
}
