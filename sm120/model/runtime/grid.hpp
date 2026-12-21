// Included inside andante::sm120::prefill after the common event primitives.
// V7 reserves ID stores on their actual export edges. The remaining two
// independent clients share L2 and DRAM. Rates are bytes per wall cycle.
struct GridService {
  ServiceClock scan, main;
  Queue writers;
  std::vector<Event> scratch;
  double now = 0, id_bytes = 0, ack = 0;
  int writing = 0, priority = 0;
  double scan_scale = 1, main_scale = 1;
  double scan_l2 = 0, scan_dram = 0, main_l2 = 0, main_dram = 0, stores = 0;
  double peak_l2 = 0, peak_dram = 0, l2_busy = 0, dram_busy = 0;
  double scan_alone = 0, scan_joint = 0, main_alone = 0, main_joint = 0;

  void configure(std::istream& in, double l2, double dram, int sms) {
    require(bool(in >> id_bytes >> ack >> priority));
    require(id_bytes > 0 && id_bytes <= 1e7 && std::fmod(id_bytes, 4.) == 0 && ack >= 1 && ack <= 1e8 &&
            priority >= 0 && priority <= 2 && 2 * sms < std::min(l2, dram));
  }
  void setup(const std::vector<Tile>& tiles, int) {
    for (const auto& t : tiles) require(t.publication >= ack + id_bytes / 2);
  }
  bool empty() const { return scan.empty() && main.empty() && writers.empty(); }
  void push(Event e) { (e.count ? main : scan).push(e); }
  void publish(const Event& e, double duration) {
    // One 32-bit ID every two edges, followed by an independent visibility wait.
    const double first = now + (duration - (ack + id_bytes / 2));
    const double last = first + id_bytes / 2;
    writers.push({first, e.slot, e.generation, 1});
    writers.push({last, e.slot, e.generation, -1});
  }
  void retire(std::vector<Event>& events) {
    collect(writers, now, scratch);
    for (const auto& e : scratch) writing += e.count;
    require(writing >= 0);
    scan.retire(events);
    main.retire(scratch);
    events.insert(events.end(), scratch.begin(), scratch.end());
  }

  // Max-min service of dominant resource shares. Increase both normalized
  // shares until either link saturates or one client is fully served.
  // The latter leaves its unused capacity for the other. Priority 1 and 2
  // test scan-first and Main-first grants without asserting makespan bounds.
  static std::pair<double, double> grants(double x, double y, double a, double b, int order) {
    auto fill = [](double r, double d, double u, double v) {
      return std::min({1., r ? (1 - u) / r : 1., d ? (1 - v) / d : 1.});
    };
    const double i = std::max(x, y), m = std::max(a, b);
    if (!i || !m || (x + a <= 1 && y + b <= 1))
      return {fill(x, y, 0, 0), fill(a, b, 0, 0)};
    const double cap = 1 / std::max(x / i + a / m, y / i + b / m);
    if (order == 1 || (!order && i <= cap)) {
      const double f = fill(x, y, 0, 0);
      return {f, std::max(0., fill(a, b, x * f, y * f))};
    }
    if (order == 2 || m <= cap) {
      const double f = fill(a, b, 0, 0);
      return {std::max(0., fill(x, y, a * f, b * f)), f};
    }
    return {cap / i, cap / m};
  }

  Step step(const Load& load, double to_ack) {
    require(!load.preparing && writing + load.active <= load.sms);
    const double w = 2. * writing;
    const double x = std::max(0., load.reads), y = x * load.spill;
    const double a = std::max(0., load.gathers), b = a * load.consumer_spill;
    const auto [f, g] = grants(x / (load.l2 - w), y / (load.dram - w),
                                a / (load.l2 - w), b / (load.dram - w), priority);
    require(f >= 0 && g >= 0 && f <= 1 && g <= 1);
    scan_scale = f ? 1 / f : INFINITY;
    main_scale = g ? 1 / g : INFINITY;
    const double next = writers.empty() ? INFINITY : writers.top().due;
    const double dt = std::min({to_ack, next - now,
                               scan.remaining(scan_scale), main.remaining(main_scale)});
    require(std::isfinite(dt) && dt >= 0);
    const double l = (w + x * f + a * g) / load.l2;
    const double d = (w + y * f + b * g) / load.dram;
    require(l <= 1 + 1e-10 && d <= 1 + 1e-10);
    peak_l2 = std::max(peak_l2, l);
    peak_dram = std::max(peak_dram, d);
    if (l >= 1 - 1e-10) l2_busy += dt;
    if (d >= 1 - 1e-10) dram_busy += dt;
    scan_l2 += dt * x * f;
    scan_dram += dt * y * f;
    main_l2 += dt * a * g;
    main_dram += dt * b * g;
    stores += dt * w;
    const double solo = 1 / std::max({1., x / (load.l2 - w), y / (load.dram - w)});
    // Compare the actual progress in this interval with the time needed
    // for that much work at the solo rate (including reserved ID writes).
    scan_alone += dt * f * (1 / solo - 1);
    scan_joint += dt * (1 - f / solo);
    const double alone = 1 / std::max({1., a / load.l2, b / load.dram});
    main_alone += dt * g * (1 / alone - 1);
    main_joint += dt * (1 - g / alone);
    scan.advance(dt, scan_scale);
    main.advance(dt, main_scale);
    return {dt, std::max(scan_scale, main_scale)};
  }

  void report(std::ostream& out) const {
    require(!writing && empty());
    out << ",\"scan_l2\":" << scan_l2 << ",\"scan_dram\":" << scan_dram
        << ",\"main_l2\":" << main_l2 << ",\"main_dram\":" << main_dram
        << ",\"stores\":" << stores << ",\"peak_l2\":" << peak_l2
        << ",\"peak_dram\":" << peak_dram << ",\"l2_busy\":" << l2_busy
        << ",\"dram_busy\":" << dram_busy << ",\"scan_alone\":" << scan_alone
        << ",\"scan_joint\":" << scan_joint
        << ",\"main_alone\":" << main_alone << ",\"main_joint\":" << main_joint;
  }
};
