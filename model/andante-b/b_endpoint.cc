// Memory-side accelerator for the publication RTX 5090 execution-driven model.
#include "b_endpoint.hpp"
#include "mailbox.h"
#include "b_rank.hpp"
#include "gpu-sim.h"
#include "shader.h"
#include "mem_fetch.h"
#include "../cuda-sim/memory.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <vector>

namespace andante_b {
namespace {
constexpr unsigned fp4_lanes = 16;
constexpr unsigned fp8_lanes = 8;
constexpr unsigned q_port = 1152;
constexpr unsigned key_port = 144;
constexpr unsigned link_port = 64;
constexpr unsigned rank_port = 32;
constexpr unsigned index_bytes = 64 * 1024;
constexpr unsigned rank_bytes = 96 * 1024;
constexpr unsigned key_bank_bytes = 32 * 144;
constexpr unsigned vectors_per_bank = 32;
constexpr unsigned sector = 32;
constexpr unsigned max_outstanding = 32;
static_assert(sizeof(andante_b_command) == 80, "Unexpected descriptor packing");

void require(bool test, const char *message) {
  if (!test) {
    std::fprintf(stderr, "Andante B mailbox error: %s\n", message);
    std::abort();
  }
}

unsigned ceil_div(unsigned value, unsigned divisor) {
  return value / divisor + (value % divisor != 0);
}

// A transfer owns its sector receipts until every issued packet returns. Byte
// enables describe the exact endpoints even when a sector is only partly used.
struct Transfer {
  uint64_t begin = 0, end = 0, cursor = 0;
  unsigned outstanding = 0;
  bool write = false;
  void start(uint64_t address, uint64_t bytes, bool store = false) {
    require(done(), "overwriting an active DMA");
    begin = address;
    end = address + bytes;
    require(end >= begin, "address range overflow");
    cursor = bytes ? (address & ~uint64_t(sector - 1)) : end;
    write = store;
  }
  bool done() const { return cursor >= end && outstanding == 0; }
};

enum Stage { descriptor, admission, load_q, scanning, publish, notify, retired };

struct Row {
  unsigned slot;
  Stage stage = descriptor;
  andante_b_command cmd{};
  uint64_t desc_addr;
  Transfer dma, aux;
  std::unique_ptr<rank_row> rank;
  std::vector<unsigned char> queries;
  std::vector<float> weights, dots, scores;
  std::vector<unsigned> winners;
  unsigned width = 0, tile = 0, q_size = 0, rank_size = 0;
  unsigned candidate = 0, element = 0, fresh = 0, sorted = 0, retained = 0;
  unsigned rank_left = 0, sort_count = 0, reorder_left = 0, link_left = 0;
  bool merging = false, selected = false, copying_ids = false;
  float maximum = -std::numeric_limits<float>::infinity();
  uint64_t admitted_cycle = 0;
  Row(unsigned s, uint64_t address) : slot(s), desc_addr(address) {
    dma.start(address, sizeof(cmd));
  }
  unsigned pair() const { return (slot % 4) / 2; }
  uint64_t total_vectors() const { return uint64_t(cmd.candidates) * cmd.group; }
  uint64_t key_index() const {
    return uint64_t(candidate) * cmd.group + (cmd.family == ANDANTE_B_M3 ? element : 0);
  }
  bool scan_ready() const {
    return stage == scanning && candidate < cmd.candidates && fresh < tile;
  }
  bool tile_closed() const { return fresh == tile || candidate == cmd.candidates; }
};

struct KeyBank {
  uint64_t address = 0;
  unsigned bytes = 0;
  Transfer dma;
  std::array<unsigned char, key_bank_bytes> data{};
  bool loaded = false;
};

struct Domain {
  unsigned base = 0, cursor = 0, victim = 0, outstanding = 0;
  unsigned q_used = 2 * key_bank_bytes;
  unsigned rank_used[2]{}, rank_turn[2]{};
  std::array<KeyBank, 2> banks;
  std::vector<std::unique_ptr<Row>> rows;
  uint64_t cycles = 0, dot_count = 0, scan_cycles = 0, rank_cycles[2]{};
  uint64_t q_read = 0, key_read = 0, link_bytes = 0, rd = 0, wr = 0;
  uint64_t scan_wait = 0, residency_wait = 0, overlap = 0, rank_traffic[2]{};
  unsigned q_high = 2 * key_bank_bytes, rank_high[2]{}, inflight_high = 0;
};

struct Receipt { Transfer *transfer; Domain *domain; };
struct Engine {
  kernel_info_t *producer = nullptr;
  bool live = false, releasing = false, progress = false;
  unsigned kernel_uid = 0;
  uint64_t stream = 0, start = 0;
  std::vector<Domain> domains;
  std::map<mem_fetch *, Receipt> receipts;
};
Engine state;

void decode(Row &r, memory_space *mem) {
  mem->read(r.desc_addr, sizeof(r.cmd), &r.cmd);
  const auto &c = r.cmd;
  require(c.version == ANDANTE_B_ABI_VERSION && c.family <= ANDANTE_B_DSA, "descriptor version or family");
  const bool m3 = c.family == ANDANTE_B_M3;
  require(c.heads > 0 && c.heads <= 64 && c.group == (m3 ? 128u : 1u) && (!m3 || c.heads == 1) &&
          (c.family != ANDANTE_B_CSA || c.heads == 64),
          "illegal D128 head count or block shape");
  require(c.k > 0 && c.k <= 2048 && c.completion && (!c.candidates || (c.q && c.keys && (m3 || c.weights))),
          "missing input, completion, or excessive K");
  require(c.ids || (!c.k && c.forced_id == UINT32_MAX), "missing result buffer");
  require(m3 || c.forced_id == UINT32_MAX, "forced ID outside block-max mode");
  r.width = m3 ? 72 : c.family == ANDANTE_B_CSA ? 68 : 132;
  r.tile = m3 ? 32 : 512;
  r.q_size = c.heads * (r.width + (m3 ? 0 : 4));
  r.rank_size = 2 * r.tile * 8 + 2 * c.k * 8 + 2 * (sizeof(uint32_t) * (c.k + (m3 ? 1 : 0) + 1));
  r.stage = admission;
}

void admit(Row &r, Domain &d, uint64_t now) {
  const unsigned pair = r.pair();
  if (r.q_size + d.q_used > index_bytes || r.rank_size + d.rank_used[pair] > rank_bytes) {
    ++d.residency_wait;
    return;
  }
  d.q_used += r.q_size;
  d.rank_used[pair] += r.rank_size;
  d.q_high = std::max(d.q_high, d.q_used);
  d.rank_high[pair] = std::max(d.rank_high[pair], d.rank_used[pair]);
  r.admitted_cycle = now;
  const auto &c = r.cmd;
  const bool m3 = c.family == ANDANTE_B_M3;
  r.rank.reset(new rank_row(c.k, c.family == ANDANTE_B_CSA, m3 || c.family == ANDANTE_B_CSA));
  r.queries.resize(r.width * c.heads);
  r.weights.resize(c.heads, 1.0f);
  r.dots.resize(c.heads);
  if (c.candidates) {
    r.dma.start(c.q, r.queries.size());
    if (!m3) r.aux.start(c.weights, c.heads * sizeof(float));
    if (r.slot != d.base) r.link_left = r.q_size;
  }
  r.stage = load_q;
}

void use_link(unsigned &remaining, unsigned &budget, Domain &d) {
  unsigned count = std::min(remaining, budget);
  remaining -= count;
  budget -= count;
  d.link_bytes += count;
  if (count) state.progress = true;
}

bool issue(Transfer &t, Domain &d, unsigned sm, gpgpu_sim *gpu, simt_core_cluster **clusters) {
  if (t.cursor >= t.end || d.outstanding == max_outstanding) return false;
  simt_core_cluster *cluster = clusters[sm];  // Publication profile has one SM per cluster.
  if (cluster->icnt_injection_buffer_full(WRITE_PACKET_SIZE + sector, t.write)) return false;
  mem_access_byte_mask_t bytes;
  for (uint64_t p = std::max(t.begin, t.cursor); p < std::min(t.end, t.cursor + sector); ++p)
    bytes.set(p % MAX_MEMORY_ACCESS_SIZE);
  mem_access_sector_mask_t sectors;
  sectors.set((t.cursor % MAX_MEMORY_ACCESS_SIZE) / sector);
  mem_access_t access(t.write ? GLOBAL_ACC_W : GLOBAL_ACC_R, t.cursor, sector, t.write,
                      active_mask_t(), bytes, sectors, gpu->gpgpu_ctx);
  mem_fetch *mf = new mem_fetch(access, nullptr, state.stream, t.write ? WRITE_PACKET_SIZE : READ_PACKET_SIZE,
                                0, sm, sm, gpu->getMemoryConfig(), gpu->gpu_tot_sim_cycle + gpu->gpu_sim_cycle);
  state.receipts.emplace(mf, Receipt{&t, &d});
  ++t.outstanding;
  ++d.outstanding;
  d.inflight_high = std::max(d.inflight_high, d.outstanding);
  (t.write ? d.wr : d.rd) += sector;
  t.cursor += sector;
  cluster->icnt_inject_request_packet(mf);
  state.progress = true;
  return true;
}

void advance(Row &r, Domain &d, memory_space *mem, unsigned &link, uint64_t now) {
  const auto &c = r.cmd;
  switch (r.stage) {
    case descriptor:
      if (r.dma.done()) decode(r, mem);
      break;
    case admission:
      admit(r, d, now);
      break;
    case load_q:
      if (r.dma.done() && r.aux.done()) {
        use_link(r.link_left, link, d);
        if (!r.link_left) {
          if (c.candidates) {
            mem->read(c.q, r.queries.size(), r.queries.data());
            if (c.family != ANDANTE_B_M3) mem->read(c.weights, 4 * c.heads, r.weights.data());
          }
          r.stage = scanning;
        }
      }
      break;
    case scanning:
      if (!r.selected) break;
      use_link(r.link_left, link, d);
      if (r.link_left) break;
      r.dma.start(c.ids, 4ull * r.winners.size(), true);
      if (c.scores) r.aux.start(c.scores, 4ull * r.scores.size(), true);
      r.stage = publish;
      break;
    case publish:
      if (!r.dma.done() || !r.aux.done()) break;
      if (!r.winners.empty()) mem->write(c.ids, r.winners.size() * 4, r.winners.data(), nullptr, nullptr);
      if (!r.scores.empty()) mem->write(c.scores, r.scores.size() * 4, r.scores.data(), nullptr, nullptr);
      r.dma.start(c.completion, 8, true);
      r.stage = notify;
      break;
    case notify:
      if (r.dma.done()) {
        uint32_t result[2] = {static_cast<uint32_t>(r.winners.size()), c.generation};
        mem->write(c.completion, sizeof(result), result, nullptr, nullptr);
        d.q_used -= r.q_size;
        d.rank_used[r.pair()] -= r.rank_size;
        std::printf("andante_b_row kernel=%u slot=%u domain=%u pair=%u family=%u generation=%u "
                    "candidates=%u count=%u admitted=%llu ready=%llu\n", state.kernel_uid, r.slot,
                    d.base / 4, r.pair(), c.family, c.generation, c.candidates, result[0],
                    (unsigned long long)r.admitted_cycle, (unsigned long long)now);
        r.stage = retired;
      }
      break;
    case retired: break;
  }
}

std::pair<uint64_t, unsigned> tile_span(const Row &r, uint64_t index) {
  uint64_t first = index / vectors_per_bank * vectors_per_bank;
  unsigned count = std::min<uint64_t>(vectors_per_bank, r.total_vectors() - first);
  return {r.cmd.keys + first * r.width, count * r.width};
}

KeyBank *lookup(Domain &d, uint64_t address, unsigned bytes) {
  for (auto &b : d.banks)
    if (b.address == address && b.bytes == bytes) return &b;
  return nullptr;
}

void fetch_tile(Domain &d, uint64_t address, unsigned bytes) {
  if (lookup(d, address, bytes)) return;
  for (unsigned i = 0; i < 2; ++i) {
    unsigned n = (d.victim + i) % 2;
    KeyBank &b = d.banks[n];
    if (!b.dma.done()) continue;
    bool needed = false;
    for (const auto &r : d.rows)
      if (r->scan_ready() && tile_span(*r, r->key_index()) == std::make_pair(b.address, b.bytes)) needed = true;
    if (needed) continue;
    b.address = address;
    b.bytes = bytes;
    b.loaded = false;
    b.dma.start(address, bytes);
    d.victim = (n + 1) % 2;
    return;
  }
}

void finish_selection(Row &r) {
  r.winners = r.rank->finish();
  if (r.cmd.forced_id != UINT32_MAX) r.winners.push_back(r.cmd.forced_id);
  if (r.slot % 2) r.link_left = 4 * r.winners.size() + 8;
  r.selected = true;
}

// One sorter and merge selector per pair. Read and write transfers for a run
// use the same 32-byte SRAM port. The network holds its operands in registers
// during its 15 compare/exchange stages. A row pauses at its tile boundary.
void rank_tick(Domain &d, unsigned pair, unsigned &port) {
  for (unsigned n = 0; n < d.rows.size(); ++n) {
    unsigned ix = (d.rank_turn[pair] + n) % d.rows.size();
    Row &r = *d.rows[ix];
    if (r.pair() != pair || r.stage != scanning || r.selected) continue;
    unsigned available = r.fresh - r.sorted;
    if (!r.rank_left) {
      if (r.reorder_left) {
        r.rank_left = r.reorder_left;
        r.reorder_left = 0;
      } else if (available >= 32 || (available && r.tile_closed())) {
        r.sort_count = std::min(32u, available);
        r.rank_left = 15 + 2 * ceil_div(r.sort_count * 8, rank_port);
        d.rank_traffic[pair] += 2 * r.sort_count * 8;
      } else if (r.tile_closed() && !available && r.fresh) {
        r.merging = true;
        unsigned runs = ceil_div(r.fresh, 32) + (r.retained != 0);
        r.retained = std::min(r.cmd.k, r.retained + r.fresh);
        r.rank_left = ceil_div(runs * 8, rank_port) + r.retained;
        d.rank_traffic[pair] += runs * 8 + r.retained * 16;
      } else if (r.candidate == r.cmd.candidates && r.fresh == 0) {
        // Fill the local result slot and drain it into the output DMA.
        unsigned bytes = 4 * (r.retained + (r.cmd.forced_id != UINT32_MAX)) + 8;
        r.copying_ids = true;
        r.rank_left = 2 * ceil_div(bytes, rank_port);
        d.rank_traffic[pair] += 2 * bytes;
      } else {
        continue;
      }
    }
    // Reserve the port for the selected operation. Its transfer and network
    // phases are serialized in this conservative slice schedule.
    port = 0;
    ++d.rank_cycles[pair];
    state.progress = true;
    if (!--r.rank_left) {
      if (r.copying_ids) {
        r.copying_ids = false;
        finish_selection(r);
      } else if (r.sort_count) {
        r.sorted += r.sort_count;
        r.sort_count = 0;
      } else if (r.merging) {
        r.merging = false;
        r.sorted = r.fresh = 0;
        if (r.candidate == r.cmd.candidates && r.retained > 1 &&
            (r.cmd.family == ANDANTE_B_M3 || r.cmd.family == ANDANTE_B_CSA)) {
          // Sort ID runs and merge 16 streams per pass before publication.
          unsigned runs = ceil_div(r.retained, 32);
          r.reorder_left = runs * 15 + 2 * ceil_div(r.retained * 8, rank_port);
          d.rank_traffic[pair] += 2 * r.retained * 8;
          while (runs > 1) {
            r.reorder_left += r.retained + ceil_div(runs * 8, rank_port);
            d.rank_traffic[pair] += r.retained * 16 + runs * 8;
            runs = ceil_div(runs, 16);
          }
        }
      }
      d.rank_turn[pair] = (ix + 1) % d.rows.size();
    } else {
      d.rank_turn[pair] = ix;
    }
    return;
  }
}

struct Ports {
  unsigned lanes = 0, q = q_port, keys = key_port, link = link_port;
  unsigned rank[2] = {rank_port, rank_port};
  // Two FP8 half-lanes or one FP4 lane consume the same arithmetic budget.
  std::vector<std::pair<uint64_t, unsigned>> broadcasts;
};

bool score_one(Row &r, Domain &d, Ports &p) {
  if (!r.scan_ready()) return false;
  const auto &c = r.cmd;
  bool m3 = c.family == ANDANTE_B_M3;
  unsigned cost = (m3 || c.family == ANDANTE_B_CSA) ? 1 : fp4_lanes / fp8_lanes;
  unsigned qbytes = r.width + (m3 ? 0 : 4);
  unsigned elements = m3 ? c.group : c.heads;
  bool emits = r.element + 1 == elements;
  if (p.lanes < cost || p.q < qbytes || (emits && (p.rank[r.pair()] < 8 || (r.pair() && p.link < 8))))
    return false;
  uint64_t ix = r.key_index();
  auto span = tile_span(r, ix);
  KeyBank *bank = lookup(d, span.first, span.second);
  if (!bank || !bank->loaded) return false;
  uint64_t addr = c.keys + ix * r.width;
  auto broadcast = std::make_pair(addr, r.width);
  if (std::find(p.broadcasts.begin(), p.broadcasts.end(), broadcast) == p.broadcasts.end()) {
    if (r.width > p.keys) return false;
    p.keys -= r.width;
    p.broadcasts.push_back(broadcast);
    d.key_read += r.width;
  }
  unsigned head = m3 ? 0 : r.element;
  float value = dot(c.family, &r.queries[head * r.width], &bank->data[addr - bank->address]);
  if (m3) r.maximum = std::max(r.maximum, value);
  else r.dots[head] = value;
  ++r.element;
  ++d.dot_count;
  p.lanes -= cost;
  p.q -= qbytes;
  d.q_read += qbytes;
  if (emits) {
    float result = m3 ? r.maximum : reduce_heads(c.family, r.dots.data(), r.weights.data(), c.heads);
    r.rank->push(result, r.candidate);
    if (c.scores) r.scores.push_back(result);
    ++r.candidate;
    ++r.fresh;
    r.maximum = -std::numeric_limits<float>::infinity();
    r.element = 0;
    p.rank[r.pair()] -= 8;
    d.rank_traffic[r.pair()] += 8;
    if (r.pair()) {
      d.link_bytes += 8;
      p.link -= 8;
    }
  }
  return true;
}

void tick(Domain &d, gpgpu_sim *gpu, simt_core_cluster **clusters, uint64_t now) {
  if (d.rows.empty()) return;
  memory_space *mem = gpu->get_global_memory();
  Ports ports;
  ports.lanes = fp4_lanes;
  ++d.cycles;
  for (auto &r : d.rows) advance(*r, d, mem, ports.link, now);
  uint64_t ranked_before = d.rank_cycles[0] + d.rank_cycles[1];
  for (unsigned p = 0; p < 2; ++p) rank_tick(d, p, ports.rank[p]);
  for (auto &b : d.banks) {
    if (b.bytes && !b.loaded && b.dma.done()) {
      mem->read(b.address, b.bytes, b.data.data());
      b.loaded = true;
    }
  }
  for (unsigned n = 0; n < d.rows.size(); ++n) {
    Row &r = *d.rows[(d.cursor + n) % d.rows.size()];
    if (r.scan_ready()) {
      auto span = tile_span(r, r.key_index());
      fetch_tile(d, span.first, span.second);
    }
  }
  // Fill a second bank ahead only after giving all current demand priority.
  for (unsigned n = 0; n < d.rows.size(); ++n) {
    Row &r = *d.rows[(d.cursor + n) % d.rows.size()];
    if (!r.scan_ready()) continue;
    uint64_t next = (r.key_index() / vectors_per_bank + 1) * vectors_per_bank;
    if (next < r.total_vectors()) {
      auto span = tile_span(r, next);
      fetch_tile(d, span.first, span.second);
      break;
    }
  }
  const uint64_t before = d.dot_count;
  unsigned misses = 0;
  while (ports.lanes && misses < d.rows.size()) {
    Row &r = *d.rows[d.cursor];
    d.cursor = (d.cursor + 1) % d.rows.size();
    if (score_one(r, d, ports)) misses = 0;
    else ++misses;
  }
  if (d.dot_count != before) {
    ++d.scan_cycles;
    if (d.rank_cycles[0] + d.rank_cycles[1] != ranked_before) ++d.overlap;
    state.progress = true;
  } else {
    for (auto &r : d.rows)
      if (r->scan_ready()) { ++d.scan_wait; break; }
  }
  // DMA arbitration sends at most the five sectors needed to refill a 144-byte
  // key per cycle. The ordinary interconnect can reject any of these packets.
  for (unsigned grant = 0; grant < ceil_div(key_port, sector); ++grant) {
    bool sent = false;
    for (unsigned n = 0; n < d.rows.size() && !sent; ++n) {
      Row &r = *d.rows[(d.cursor + n) % d.rows.size()];
      sent = issue(r.dma, d, r.slot, gpu, clusters) || issue(r.aux, d, r.slot, gpu, clusters);
    }
    for (auto &b : d.banks)
      if (!sent) sent = issue(b.dma, d, d.base, gpu, clusters);
    if (!sent) break;
  }
}

void print_domain(const Domain &d) {
  std::printf("andante_b_ports base=%u rank0_bytes=%llu rank1_bytes=%llu rank_scan_overlap=%llu\n",
              d.base, (unsigned long long)d.rank_traffic[0], (unsigned long long)d.rank_traffic[1],
              (unsigned long long)d.overlap);
  std::printf("andante_b_domain base=%u cycles=%llu dots=%llu scan_busy=%llu scan_wait=%llu "
              "rank0_busy=%llu rank1_busy=%llu q_bytes=%llu key_bytes=%llu link_bytes=%llu "
              "mem_read_sector_bytes=%llu mem_write_sector_bytes=%llu q_high=%u rank0_high=%u "
              "rank1_high=%u outstanding_high=%u residency_wait=%llu\n",
              d.base, (unsigned long long)d.cycles, (unsigned long long)d.dot_count,
              (unsigned long long)d.scan_cycles, (unsigned long long)d.scan_wait,
              (unsigned long long)d.rank_cycles[0], (unsigned long long)d.rank_cycles[1],
              (unsigned long long)d.q_read, (unsigned long long)d.key_read,
              (unsigned long long)d.link_bytes, (unsigned long long)d.rd,
              (unsigned long long)d.wr, d.q_high, d.rank_high[0], d.rank_high[1],
              d.inflight_high, (unsigned long long)d.residency_wait);
}

}  // namespace

bool acquire(gpgpu_sim *gpu, kernel_info_t *kernel) {
  bool fence = kernel->name() == "andante_b_submit";
  if ((!fence && kernel->name() != "andante_b_enqueue") || state.releasing) return false;
  require(!state.live, "overlapping producer launches require separate submission windows");
  require(!gpu->cycle_insn_cta_max_hit(), "producer interrupted by simulator limit");
  const auto *cfg = gpu->getShaderCoreConfig();
  require(cfg->n_simt_cores_per_cluster == 1, "one SM per cluster required");
  unsigned slots = cfg->num_shader();
  memory_space *mem = gpu->get_global_memory();
  state.domains.clear();
  state.domains.resize(ceil_div(slots, 4));
  uint64_t zero = 0;
  unsigned count = 0;
  for (unsigned s = 0; s < slots; ++s) {
    uint64_t cmd = 0, addr = ANDANTE_B_MAILBOX_BASE + uint64_t(s) * 8;
    mem->read(addr, 8, &cmd);
    if (!cmd) continue;
    Domain &d = state.domains[s / 4];
    d.base = (s / 4) * 4;
    d.rows.emplace_back(new Row(s, cmd));
    mem->write(addr, 8, &zero, nullptr, nullptr);
    ++count;
  }
  if (!count) return false;
  state.start = gpu->gpu_tot_sim_cycle + gpu->gpu_sim_cycle;
  state.stream = kernel->get_streamID();
  state.producer = fence ? kernel : nullptr;
  state.kernel_uid = kernel->get_uid();
  state.live = true;
  state.progress = true;
  std::printf("andante_b_acquire kernel=%u cycle=%llu slots=%u fp4_lanes=%u fp8_lanes=%u q_port=%u\n",
              kernel->get_uid(), (unsigned long long)state.start, count, fp4_lanes, fp8_lanes, q_port);
  return fence;
}

bool active() { return state.live; }
bool holds(const kernel_info_t *kernel) { return kernel && state.producer == kernel; }
bool progressed() {
  bool value = state.progress;
  state.progress = false;
  return value;
}

bool receive(mem_fetch *packet) {
  auto it = state.receipts.find(packet);
  if (it == state.receipts.end()) return false;
  --it->second.transfer->outstanding;
  --it->second.domain->outstanding;
  state.receipts.erase(it);
  state.progress = true;
  delete packet;
  return true;
}

void cycle(gpgpu_sim *gpu, simt_core_cluster **clusters) {
  if (!active()) return;
  uint64_t now = gpu->gpu_tot_sim_cycle + gpu->gpu_sim_cycle;
  bool live = false;
  for (auto &d : state.domains) {
    if (d.rows.empty()) continue;
    bool pending = false;
    for (auto &r : d.rows) pending |= r->stage != retired;
    if (pending) tick(d, gpu, clusters, now);
    for (auto &r : d.rows) live |= r->stage != retired;
  }
  if (live || !state.receipts.empty()) return;
  for (const auto &d : state.domains)
    if (!d.rows.empty()) print_domain(d);
  std::printf("andante_b_release kernel=%u cycle=%llu service_cycles=%llu\n", state.kernel_uid,
              (unsigned long long)now, (unsigned long long)(now - state.start));
  kernel_info_t *kernel = state.producer;
  state.producer = nullptr;
  state.live = false;
  if (kernel) {
    state.releasing = true;
    gpu->set_kernel_done(kernel);
    state.releasing = false;
  }
  state.domains.clear();
}
}  // namespace andante_b
