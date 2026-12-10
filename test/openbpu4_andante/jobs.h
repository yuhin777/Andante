// Included inside Driver. Only the production IRAM preload, DDR and host
// status pins participate in these tests. Each call to run starts a new launch.
void jobs(const std::string& dir) {
    require(TEST_IDX, "IDX jobs require ENABLE_IDX=1");
    const Bytes code = read_file(dir + "/code.bin", CodeBytes);
    constexpr uint64_t base = 0x100000000ULL;
    enum Trial { Normal, Reservation, Overlap, Atomic, Close, Reject, Truncation, Fused, Dense };
    struct Job {
        unsigned rows, keys;
        bool csa;
        Trial trial;
        size_t desc, q, qs, w, k, ks;
    };
    std::vector<Job> jobs;
    auto put = [&](size_t off, uint64_t value) {
        std::memcpy(&memory.at(off), &value, 8);
    };
    auto word = [&](size_t off) {
        uint64_t value;
        std::memcpy(&value, &memory.at(off), 8);
        return value;
    };
    auto weight = [&](const Job& j, unsigned head, uint32_t bits) {
        std::memcpy(&memory.at(j.w + 4*head), &bits, 4);
    };
    auto fp4 = [&](const Job& j, bool query, unsigned v, unsigned d, uint8_t nibble) {
        const unsigned tile = query ? 8 : 32;
        const size_t half = (v/tile*2 + d/64)*tile + v%tile;
        auto& byte = memory.at((query ? j.q : j.k) + half*32 + d%64/2);
        const unsigned shift = (d%2)*4;
        byte = (byte & ~(15u << shift)) | (nibble << shift);
    };
    unsigned accepted = 0;
    auto reset = [&]() {
        std::fill(memory.begin(), memory.end(), 0);
        std::fill(memory.begin() + 0x40000, memory.begin() + 0x200000, 0xcc);
        jobs.clear();
        accepted = 0;
    };
    auto add = [&](bool csa, unsigned rows, unsigned q0, unsigned capacity,
                   Trial trial = Normal) {
        // jobs.S consumes a 128-byte descriptor followed by three u64s.
        // Inputs are shared across harts. Each job has private physical planes.
        const size_t desc = jobs.size()*256, q = 0x200000 + jobs.size()*0x40000;
        const unsigned keys = csa ? std::min(capacity, (q0+1)/4) : q0/128*128;
        const size_t ks = keys > 2048 ? DdrBytes - 4*keys : q + 0x24000;
        const Job j{rows, keys, csa, trial, desc, q, q+4096, q+4352, q+8192, ks};
        require(q + 0x40000 <= DdrBytes && j.k + 64*((keys+31)/32*32) <= ks,
                "IDX test plane allocation");
        if (desc) put(desc - 256 + 144, 1);
        put(desc, (uint64_t(q0) << 32) | (rows << 24) | (unsigned(csa) << 16) | 1);
        put(desc+8, (uint64_t(0xc0010000u + jobs.size()) << 32) | capacity);
        if (keys) {
            put(desc+16, base+j.q);
            put(desc+24, base+j.qs);
            put(desc+32, csa ? base+j.w : 0);
            put(desc+40, base+j.k);
            put(desc+48, base+j.ks);
            const unsigned vectors = csa ? 64 : rows;
            std::fill_n(&memory.at(j.qs), 256, 255);
            std::fill_n(&memory.at(j.qs), 4*vectors, 127);
            std::fill_n(&memory.at(j.ks), ((keys+15)/16)*64, 255);
            std::fill_n(&memory.at(j.ks), 4*keys, 127);
        }
        // Alternate destinations and independently wrap both slot parities.
        // Use slot 1 for destination 0 and slot 0 for destination 1.
        put(desc+128, ((accepted & 1)^1) | ((accepted & 3) << 4));
        put(desc+136, trial);
        if (trial != Reject) ++accepted;
        jobs.push_back(j);
        return j;
    };

    // Generate logical vectors first and score them with exact integers. At
    // most 128 * 6 * 6 * 64 * 3 fits in the FP32 significand. This checks
    // every dimension, scale and head without sharing the RTL reduction order.
    std::array<uint32_t,512> dense_ids;
    auto dense = [&](const Job& j) {
        uint32_t seed = 0x741bb32d;
        auto next = [&]() {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            return seed;
        };
        auto plane = [&](bool query, unsigned count) {
            std::vector<std::array<int,128>> values(count);
            constexpr uint8_t e2m1[] = {0, 2, 4, 5};
            for (unsigned v = 0; v < count; ++v) {
                for (unsigned s = 0; s < 4; ++s) {
                    const unsigned shift = next() & 1;
                    memory.at((query ? j.qs : j.ks)+4*v+s) = 127+shift;
                    for (unsigned d = 32*s; d < 32*s+32; ++d) {
                        const unsigned x = next() & 7;
                        const int mag = (x & 3) << shift;
                        values[v][d] = (x & 4) ? -mag : mag;
                        fp4(j, query, v, d, e2m1[x & 3] | ((x & 4) << 1));
                    }
                }
            }
            return values;
        };
        const auto q = plane(true, j.csa ? 64 : j.rows);
        const auto k = plane(false, j.keys);
        std::vector<int> scores(j.csa ? j.keys : j.keys/128);
        dense_ids.fill(UINT32_MAX);
        for (unsigned v = 0; v < q.size(); ++v) {
            const int w = int(next()%7)-3;
            if (j.csa) {
                const float f = w;
                std::memcpy(&memory.at(j.w+4*v), &f, 4);
            } else {
                std::fill(scores.begin(), scores.end(), -10000);
            }
            for (unsigned u = 0; u < j.keys; ++u) {
                int dot = 0;
                for (unsigned d = 0; d < 128; ++d) dot += q[v][d] * k[u][d];
                if (j.csa) scores[u] += w * std::max(dot, 0);
                else scores[u/128] = std::max(scores[u/128], dot);
            }
            if (j.csa && v != 63) continue;
            std::vector<unsigned> ids(scores.size());
            for (unsigned i = 0; i < ids.size(); ++i) ids[i] = i;
            std::sort(ids.begin(), ids.end(), [&](unsigned a, unsigned b) {
                if (scores[a] != scores[b]) return scores[a] > scores[b];
                return j.csa ? a > b : a < b;
            });
            ids.resize(j.csa ? 512 : 15);
            std::sort(ids.begin(), ids.end());
            if (!j.csa) ids.push_back(j.keys/128);
            std::copy(ids.begin(), ids.end(), dense_ids.begin() + (j.csa ? 0 : 16*v));
        }
    };

    auto run = [&](const std::string& name, uint64_t timeout = 500000) {
        launch(code, 1, timeout);
        require(!d.first_err_o, name + " fault " + std::to_string(d.first_err_o) +
                " at " + std::to_string(d.err_addr_o));
        std::array<uint64_t, 17> expected{};
        for (unsigned i = 0; i < jobs.size(); ++i) {
            const Job& j = jobs[i];
            const unsigned r = j.rows, k = j.keys, g = (k+15)/16;
            const unsigned setup = j.csa ? 72 : 8*((r+7)/8) + (r+15)/16;
            const unsigned writes = j.csa ? 16 : (r+1)/2;
            const unsigned winners = j.csa ? std::min(k,512u) : std::min(k/128,15u);
            const bool reject = j.trial == Reject;
            std::array<uint32_t,512> ids;
            ids.fill(0x5a5a5a5a);
            if (reject) {
                ++expected[1];
            } else {
                const unsigned reads = k ? setup + 17*g : 0;
                const unsigned vectors = j.csa ? 64 : r;
                ++expected[0];
                expected[1] += j.trial == Overlap ? 6 : 0;
                expected[2] += reads;
                expected[3] += reads;
                expected[4] += reads*64;
                expected[5] += reads*64;
                expected[6] += 32*g*((vectors+P-1)/P);
                expected[7] += 2*vectors*k;
                expected[8] += j.trial == Overlap ? 8*8*32/P : 0;
                expected[11] += g;
                expected[12] += j.csa ? (k+255)/256 : 0;
                expected[13] += winners*r;
                expected[14] += writes;
                expected[15] += writes;
                ++expected[16];
                std::fill_n(ids.begin(), writes*32, UINT32_MAX);
                if (j.trial == Dense) {
                    ids = dense_ids;
                } else if (j.csa) {
                    for (unsigned u = 0; u < winners; ++u) ids[u] = k-winners+u;
                    if (j.trial == Fused) ids[0] = 0; // Drop ID 1 instead of ID 0.
                } else {
                    for (unsigned row = 0; row < r; ++row) {
                        const bool negative = j.trial == Truncation && row == 1;
                        for (unsigned u = 0; u < winners; ++u) ids[16*row+u] = u+negative;
                        ids[16*row+winners] = k/128;
                    }
                }
            }
            if (j.trial == Close) continue;
            for (unsigned c = 0; c < TEST_CORES; ++c) {
                const auto report = 0x40000*(1+c) + 4096*i;
                const auto label = name + " core " + std::to_string(c) + " job " + std::to_string(i);
                for (unsigned l = 0; l < 8; ++l) {
                    const auto status = word(report+8*l), errors = word(report+64+8*l);
                    require(status == (reject ? UINT32_MAX : 0) && !errors,
                            label + " lane " + std::to_string(l) + " status " +
                            std::to_string(status) + " diagnostic " + std::to_string(errors));
                }
                for (unsigned u = 0; u < ids.size(); ++u) {
                    uint32_t got;
                    std::memcpy(&got, &memory.at(report+256+4*u), 4);
                    require(got == ids[u], label + " word " + std::to_string(u) + " expected " +
                            std::to_string(ids[u]) + " got " + std::to_string(got));
                }
            }
        }
        for (unsigned c = 0; c < TEST_CORES; ++c) {
            auto total = [&](unsigned i) { return field(d.idx_totals_o, 24, c, i); };
            auto last = [&](unsigned i) { return field(d.idx_snapshot_o, 34, c, i); };
            require(d.perf_counters_o[c*PerfWords] == 1, name + " missing CTA release");
            require(total(10) <= total(8) && total(10) <= total(6) &&
                    (!expected[8] || total(10)), name + " missing K16/IDX overlap");
            expected[10] = total(10);
            for (unsigned i = 0; i < 24; ++i) {
                require(total(i) == last(i) && (i >= 17 || total(i) == expected[i]),
                        name + " counter " + std::to_string(i) + " total/snapshot " +
                        std::to_string(total(i)) + "/" + std::to_string(last(i)));
            }
            require(last(24) && last(24) < last(31) && last(31)+1 == last(32) &&
                    (!last(33) || last(33) == last(32)), name + " last publication");
            if (jobs.back().trial == Close) require(!last(33), "Unwaited close woke a waiter");
        }
        auto l2 = [&](unsigned i) { return field(d.l2_idx_perf_o, 13, 0, i); };
        require(l2(2)+l2(5)+l2(8) == TEST_CORES*expected[2], name + " L2 request attribution");
        std::cout << "PASS IDX " << name << " (" << jobs.size() << " records, "
                  << d.elapsed_cycles_o << " cycles)" << std::endl;
    };

    // Replay one descriptor at the same AXI stall phase. Cancel on the
    // first successful Visit 2, then one edge later. Board-visible counters
    // must distinguish a cancelled claim from an admitted, aborted job.
    reset();
    add(false, 1, 128, 0);
    const uint64_t phase = tick % 105; // request-channel periods 3, 5 and 7
    run("probe deadline reference");
    uint64_t admit = field(d.idx_snapshot_o, 34, 0, 24);
    for (unsigned c = 1; c < TEST_CORES; ++c) {
        admit = std::min(admit, field(d.idx_snapshot_o, 34, c, 24));
    }
    for (unsigned extra : {0, 1}) {
        reset();
        add(false, 1, 128, 0);
        tick += (phase + 105 - tick % 105) % 105; // previous launch fully drained
        launch(code, 1, admit + extra);
        require(d.first_err_o == 7, "Expected timeout at IDX admission");
        uint64_t claims = 0;
        for (unsigned c = 0; c < TEST_CORES; ++c) {
            claims += field(d.idx_totals_o, 24, c, 0);
            require(!field(d.idx_totals_o, 24, c, 16) &&
                    !field(d.idx_snapshot_o, 34, c, 0) && !d.perf_counters_o[c*PerfWords],
                    "Cancelled claim published a result");
        }
        require((claims != 0) == (extra != 0), "Incorrect claim on Visit 2 timeout");
    }
    std::cout << "PASS IDX cancellation at Visit 2 and the following edge" << std::endl;

    reset();
    add(false, 3, 0, 0, Reservation);
    add(true, 1, 2, 1);
    add(false, 1, 127, 0);
    add(false, 2, 127, 0, Reject);
    auto bad = add(false, 1, 0, 0, Reject);
    memory[bad.desc+127] = 1;
    bad = add(false, 1, 0, 0, Reject);
    put(bad.desc, 0xffffffff01000001ULL);
    bad = add(true, 1, 2, 1, Reject);
    put(bad.desc+16, base);
    for (uint64_t address : std::array<uint64_t,3>{base+DdrBytes, base+DdrBytes-63, UINT64_MAX-63}) {
        bad = add(true, 1, 3, 1, Reject);
        put(bad.desc+48, address);
    }
    auto end = add(true, 1, 3, 1);
    put(end.desc+48, base+DdrBytes-64);
    std::fill_n(memory.end()-64, 64, 255);
    std::fill_n(memory.end()-64, 4, 127);
    run("empty histories, LR/SC, descriptor rejection and exact-end span");

    reset();
    for (unsigned r : {1,2,3,4,7,8,16,31,32}) add(false, r, 128, 0, r == 8 ? Atomic : Normal);
    add(false, 1, 15*128, 0);
    add(false, 1, 16*128, 0, Overlap);
    auto m = add(false, 3, 16*128, 0, Truncation);
    // Blocks 0 and 15 differ only in the discarded bit of the low dot.
    // Fourteen larger maxima leave one slot. Native truncation ties, so 0 wins.
    fp4(m, true, 0, 0, 2);
    fp4(m, true, 0, 32, 2);
    memory[m.qs+1] = 103;
    fp4(m, true, 1, 127, 2);
    for (unsigned u = 0; u < m.keys; ++u) {
        const unsigned b = u/128;
        fp4(m, false, u, 0, b && b < 15 ? 4 : 2);
        fp4(m, false, u, 32, b == 15 ? 5 : 4);
        // All negative on row 1. The last Key improves each later block
        // from -3 to -1. Row 2 stays all zero and prefers smaller IDs.
        fp4(m, false, u, 127, b && u%128 == 127 ? 10 : 13);
    }
    run("MSA row tails, signed maxima, native truncation, K16 overlap and AMO");

    reset();
    for (unsigned v : {1,15,16,17,255,256,257,511,512,513,769})
        add(true, 1, 4*v-1, v == 17 ? 32 : v);
    auto f = add(true, 1, 2051, 513, Fused);
    // ID 0 scores zero. ID 1 scores fma(3,1+2^-23,-(3+2^-21)) = -2^-23.
    // IDs 2..512 need head 63's final high-half nibble to overcome head 1.
    fp4(f, true, 0, 0, 2);
    fp4(f, true, 1, 1, 2);
    fp4(f, true, 63, 127, 2);
    weight(f, 0, 0x3f800001);
    weight(f, 1, 0xc0400002);
    weight(f, 63, 0x40800000);
    fp4(f, false, 1, 0, 5);
    for (unsigned u = 1; u < f.keys; ++u) {
        fp4(f, false, u, 1, 2);
        if (u > 1) fp4(f, false, u, 127, 2);
    }
    run("CSA visible prefixes, masked scales, region boundaries and fused cutoff");

    reset();
    dense(add(false, 31, 17*128, 0, Dense));
    run("dense MSA signed block maxima and Top15");
    reset();
    dense(add(true, 1, 4*769-1, 769, Dense));
    run("dense CSA weighted Top512 across four regions");

    auto fault = [&](unsigned group, unsigned lane, unsigned kind) {
        const uint64_t detail = ((word(jobs.back().desc+8) >> 32) << 25) |
                                (group << 9) | (lane << 3) | kind;
        launch(code, 1, 50000);
        require(d.first_err_o == 8 && d.err_addr_o == 0x0800ff80 && d.idx_fault_info_o == detail,
                "IDX numeric fault " + std::to_string(kind) + " expected detail " +
                std::to_string(detail) + " got " + std::to_string(d.idx_fault_info_o) +
                " code " + std::to_string(d.first_err_o));
        const auto c = d.err_core_id_o;
        require(c < TEST_CORES && !d.perf_counters_o[c*PerfWords] &&
                field(d.idx_totals_o,24,c,0) == jobs.size() &&
                field(d.idx_totals_o,24,c,16) == jobs.size()-1 &&
                !field(d.idx_snapshot_o,34,c,0), "Fault released CTA or published failed job");
    };
    reset();
    add(false, 3, 0, 0);
    m = add(false, 1, 128, 0);
    memory[m.ks+4] = 255;
    fault(0,1,1);
    reset();
    f = add(true, 1, 3, 1);
    memory[f.qs] = memory[f.ks] = 255;
    weight(f, 0, 0x7fc00000);
    fault(0,0,0);
    reset();
    f = add(true, 1, 3, 1);
    weight(f, 63, 0x7f800000);
    fault(0,63,2);
    // Overflow on Key 15 of the last chunk of group 0. On a low beat
    // only the dot at row 31 faults. On a high beat the updated maximum
    // also faults and its lower lane number (Key 15) wins arbitration.
    for (unsigned d_index : {63,127}) {
        reset();
        m = add(false, 32, 128, 0);
        fp4(m, true, 31, d_index, 2);
        fp4(m, false, 15, d_index, 2);
        memory[m.qs+31*4+d_index/32] = memory[m.ks+15*4+d_index/32] = 254;
        memory[m.ks+16*4] = 255;
        if (d_index == 63) fault(0,31,3);
        else fault(0,15,4);
        require(field(d.idx_totals_o,24,d.err_core_id_o,3) == 34 + 2*17,
                "Expected Q setup and two complete Key groups before the dot fault");
    }
    reset();
    f = add(true, 1, 4*19-1, 19);
    fp4(f, true, 1, 0, 2);
    fp4(f, false, 18, 0, 4);
    weight(f, 1, 0x7f7fffff);
    fault(1,2,4);
    std::cout << "PASS IDX numeric fields 0..4 and first-fault retention" << std::endl;

    // Rewrite the exact planes which faulted, without a platform reset.
    reset();
    add(true, 1, 4*19-1, 19);
    add(false, 1, 128, 0, Close);
    run("fault recovery and END_WARP drain");
    if (*Verilated::commandArgsPlusMatch("idx-long")) {
        reset();
        add(true, 1, 524287, 131072);
        run("maximum CSA prefix", 20000000);
    }
}
