// Included inside andante::sm120::prefill after the common event primitives.
// V7 reserves ID stores on their actual export edges. The remaining two
// independent clients share L2 and DRAM. Rates are bytes per wall cycle.
struct GridService {
  ServiceClock scan, main;
  Queue writers, launches;
  // V8 separates wall-clock launch, private Q preload and reusable K reads.
  double launch = 0, preload = 0, query = 0, clear = 0;
  // Pending tiles are launching or waiting only for local heap clear.
  int pending = 0, loading = 0, per_source = 0;
  double key_cycles(const Tile& t) const {
    return t.body - launch - std::max(preload, clear);
  }
  double key_rate(const Tile& t) const {
    return (t.ingress_bytes - query) / key_cycles(t);
  }
  std::vector<Event> scratch;
  double now = 0, id_bytes = 0, ack = 0;
  int writing = 0, priority = 0;
  int windows = 1;
  double row_gap = 0;
  double scan_scale = 1, main_scale = 1;
  double scan_l2 = 0, scan_dram = 0, main_l2 = 0, main_dram = 0, stores = 0;
  double peak_l2 = 0, peak_dram = 0, l2_busy = 0, dram_busy = 0;
  double scan_alone = 0, scan_joint = 0, main_alone = 0, main_joint = 0;
  // Sensitivity controls. A grid may inherit pressure from
  // its own earlier overlap, never from a previous grid.
  bool private_ports = false, persist = false, exposed = false;
  double extra_reads = 0, extra_per_l2 = 0;
  double concurrent_main_l2 = 0, residual_main_l2 = 0, extra_dram = 0;

  void configure(std::istream& in, double l2, double dram, int sms, int version) {
    require(bool(in >> id_bytes >> ack >> priority));
    require(id_bytes > 0 && id_bytes <= 1e7 && std::fmod(id_bytes, 4.) == 0 && ack >= 1 && ack <= 1e8 &&
            priority >= 0 && priority <= 2 && 2 * sms < std::min(l2, dram));
    if (version >= 8) {
      require(bool(in >> launch >> preload >> query >> per_source));
      require(launch >= 1 && preload >= 1 && query >= 32 && std::fmod(query, 32.) == 0 &&
              (per_source == 0 || per_source == 1));
    }
    if (version >= 9) {
      require(bool(in >> private_ports >> extra_reads >> persist));
      // Exposure requires concurrent service. Under strict priority a positive
      // offer can receive a zero grant. Keep these counterfactuals separate.
      require(extra_reads >= 0 && !((private_ports || priority) && extra_reads));
    }
    if (version == 10) {
      windows = 8;
      const double k = id_bytes / (4 * windows);
      require(k == 512 || k == 2048);
      clear = 2 * k;
      // The first row spends 9K+130 clocks sorting. Later rows also
      // have a one-clock handoff after the preceding final transfer.
      row_gap = 9 * k + 131;
    }
  }
  void setup(const std::vector<Tile>& tiles, int) {
    const double sorting = windows == 1 ? 0 : windows * row_gap - 1;
    for (const auto& t : tiles)
      require(t.publication >= ack + id_bytes / 2 + sorting && key_cycles(t) > 0 &&
              t.ingress_bytes >= query);
    if (extra_reads) {
      double bytes = 0;
      for (const auto& t : tiles) bytes += t.consumer_bytes;
      require(extra_reads <= bytes);
      extra_per_l2 = extra_reads / bytes;
    }
  }
  bool empty() const {
    return scan.empty() && main.empty() && writers.empty() && launches.empty() && !pending && !loading;
  }
  void push(Event e) { (e.count ? main : scan).push(e); }
  void begin(const Tile& t, int slot, int generation, double& reads) {
    if (query) {
      launches.push({now + launch, slot, generation, -1});
      ++pending;
    } else {
      scan.push({t.body, slot, generation, 0});
      reads += key_rate(t);
    }
  }
  void begin_keys(const Tile& t, const Event& e, double& reads) {
    if (e.count == -1) {
      require(loading > 0);
      --loading;
      // Only Q consumes bandwidth. If it finishes first, park this tile
      // until clear completes on the wall clock, even if other scans slow.
      if (now < e.clear_due) {
        launches.push({e.clear_due, e.slot, e.generation, -2});
        ++pending;
        return;
      }
    } else {
      require(e.count == -2);
    }
    scan.push({key_cycles(t), e.slot, e.generation, 0});
    reads += key_rate(t);
  }
  void publish(const Event& e, double duration) {
    // One 32-bit ID every two edges. The last row ends at the beginning
    // of the visibility wait. No bandwidth is held during intervening sorts.
    const double width = id_bytes / (2 * windows);
    const double first = now + (duration - (ack + id_bytes / 2 + (windows - 1) * row_gap));
    for (int row = 0; row < windows; ++row) {
      const double start = first + row * (width + row_gap);
      writers.push({start, e.slot, e.generation, 1});
      writers.push({start + width, e.slot, e.generation, -1});
    }
  }
  void retire(std::vector<Event>& events) {
    collect(writers, now, scratch);
    for (const auto& e : scratch) writing += e.count;
    require(writing >= 0);
    scan.retire(events);
    collect(launches, now, scratch);
    for (const auto& e : scratch) {
      --pending;
      if (e.count == -2) {
        events.push_back(e);
      } else {
        ++loading;
        scan.push({preload, e.slot, e.generation, -1, now + clear});
      }
    }
    main.retire(scratch);
    if (!scratch.empty()) exposed = false;
    events.insert(events.end(), scratch.begin(), scratch.end());
  }

  // Max-min service of dominant resource shares. Increase both normalized
  // shares until either link saturates or one client is fully served.
  // The latter leaves its unused capacity for the other. Priority 1 and 2
  // test scan-first and Main-first grants without asserting makespan bounds.
  static std::pair<double, double> grants(double x, double y, double a, double b, int order,
                                          int scan_sources = 0, int main_sources = 0) {
    auto fill = [](double r, double d, double u, double v) {
      return std::min({1., r ? (1 - u) / r : 1., d ? (1 - v) / d : 1.});
    };
    const double i = std::max(x, y), m = std::max(a, b);
    if (!i || !m || (x + a <= 1 && y + b <= 1))
      return {fill(x, y, 0, 0), fill(a, b, 0, 0)};
    // Raise each aggregate L2 rate in proportion to its source count.
    // x and a are L2 rates normalized by the same remaining link capacity.
    const bool sources = !order && scan_sources && main_sources;
    const double di = sources ? x / scan_sources : i;
    const double dm = sources ? a / main_sources : m;
    const double cap = 1 / std::max(x / di + a / dm, y / di + b / dm);
    if (order == 1 || (!order && di <= cap)) {
      const double f = fill(x, y, 0, 0);
      return {f, std::max(0., fill(a, b, x * f, y * f))};
    }
    if (order == 2 || dm <= cap) {
      const double f = fill(a, b, 0, 0);
      return {std::max(0., fill(x, y, a * f, b * f)), f};
    }
    return {cap / di, cap / dm};
  }

  using Grant = std::pair<double, double>;
  using JointLimit = Grant (*)(Grant, double, double, double, double);

  Step step(const Load& load, double to_ack, double main_budget = INFINITY,
            JointLimit limit = nullptr) {
    require(!load.preparing && writing + load.active <= load.sms);
    const double w = 2. * writing;
    require(pending >= 0 && loading >= 0 && pending + loading <= load.active);
    const double q = loading ? loading * query / preload : 0;
    const double k = std::max(0., load.reads);
    const double x = k + q, y = k * load.spill + q;
    const double a = std::max(0., load.gathers), base = a * load.consumer_spill;
    const bool overlap = x > 0 && a > 0;
    const double extra = (overlap || exposed) ? a * extra_per_l2 : 0;
    const double b = base + extra;
    const double solo = 1 / std::max({1., x / (load.l2 - w), y / (load.dram - w)});
    // Interference-induced reads count as joint delay, even on a persistent tail.
    const double alone = 1 / std::max({1., a / load.l2, base / load.dram});
    const double ix = x / (load.l2 - w), iy = y / (load.dram - w);
    const double ax = a / (load.l2 - w), ay = b / (load.dram - w);
    const auto hard = private_ports ? std::make_pair(solo, alone) :
        grants(ix, iy, ax, ay, priority, per_source ? load.active - pending : 0, load.sms);
    // The optional policy only tightens a shared, simultaneous grant. Apply
    // it before computing event times, bandwidth use and both work clocks.
    const auto [f, g] = limit && overlap && !private_ports ?
        limit(hard, ix, iy, ax, ay) : hard;
    require(f <= hard.first && g <= hard.second);
    require(f >= 0 && g >= 0 && f <= 1 && g <= 1);
    scan_scale = f ? 1 / f : INFINITY;
    main_scale = g ? 1 / g : INFINITY;
    const double next = writers.empty() ? INFINITY : writers.top().due;
    const double issued = launches.empty() ? INFINITY : launches.top().due;
    const double dt = std::min({to_ack, next - now, issued - now,
                               scan.remaining(scan_scale), main.remaining(main_scale),
                               main_budget * main_scale});
    require(std::isfinite(dt) && dt >= 0);
    // M0 has two independent copies of each link. Report the busier copy.
    const double l = (private_ports ? std::max(w + x * f, a * g) : w + x * f + a * g) / load.l2;
    const double d = (private_ports ? std::max(w + y * f, b * g) : w + y * f + b * g) / load.dram;
    require(l <= 1 + 1e-10 && d <= 1 + 1e-10);
    peak_l2 = std::max(peak_l2, l);
    peak_dram = std::max(peak_dram, d);
    if (l >= 1 - 1e-10) l2_busy += dt;
    if (d >= 1 - 1e-10) dram_busy += dt;
    scan_l2 += dt * x * f;
    scan_dram += dt * y * f;
    main_l2 += dt * a * g;
    main_dram += dt * b * g;
    if (overlap) concurrent_main_l2 += dt * a * g;
    else if (exposed) residual_main_l2 += dt * a * g;
    extra_dram += dt * extra * g;
    if (persist && overlap && dt > 0) exposed = true;
    stores += dt * w;
    // Compare the actual progress in this interval with the time needed
    // for that much work at the solo rate (including reserved ID writes).
    scan_alone += dt * f * (1 / solo - 1);
    scan_joint += dt * (1 - f / solo);
    main_alone += dt * g * (1 / alone - 1);
    main_joint += dt * (1 - g / alone);
    scan.advance(dt, scan_scale);
    main.advance(dt, main_scale);
    return {dt, std::max(scan_scale, main_scale)};
  }

  void report(std::ostream& out) const {
    require(!writing && !exposed && empty());
    if (private_ports || extra_reads)
      out << ",\"concurrent_main_l2\":" << concurrent_main_l2
          << ",\"residual_main_l2\":" << residual_main_l2 << ",\"extra_dram\":" << extra_dram;
    out << ",\"scan_l2\":" << scan_l2 << ",\"scan_dram\":" << scan_dram
        << ",\"main_l2\":" << main_l2 << ",\"main_dram\":" << main_dram
        << ",\"stores\":" << stores << ",\"peak_l2\":" << peak_l2
        << ",\"peak_dram\":" << peak_dram << ",\"l2_busy\":" << l2_busy
        << ",\"dram_busy\":" << dram_busy << ",\"scan_alone\":" << scan_alone
        << ",\"scan_joint\":" << scan_joint
        << ",\"main_alone\":" << main_alone << ",\"main_joint\":" << main_joint;
  }
};
