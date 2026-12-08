#include "measurement.hpp"
#ifdef NDEBUG
#error Replay requires assertions
#endif
#include "reader.h"
#include "wave.h"
#include <queue>
#include <iomanip>
#include <chrono>
using namespace andante;
using namespace measurement;
using Pending=pair<U,U>;
struct Reader {
  Scan main;
  priority_queue<Pending,vector<Pending>,greater<Pending>> replies;
  U first=0, fence=0, previous=0;
  vector<Opportunity> attempts;
  unsigned misses=0, first_checks=0;

  void observe(U now) {
    const auto& stats = main.stats();
    if (stats.checks == attempts.size()) return;
    assert(stats.checks == attempts.size()+1);
    attempts.push_back({now, stats.misses != misses, stats.first_checks != first_checks});
    misses = stats.misses;
    first_checks = stats.first_checks;
  }
};
struct Gap {
  vector<uint32_t> first;
  vector<U> hist;
  U total=0, twice=0, sum=0, largest=0, nsec=0;
  Gap(int h):first(85ull*(h/64)*34), hist(1<<20), nsec((h/64)*34) {}
  void clear(){fill(first.begin(),first.end(),0);}
  void add(unsigned j,U dt,U sector,bool lower) {
    assert(dt<0x7fffffff && sector<nsec);
    uint32_t& word=first[(j/2)*nsec+sector];
    if (!word) {word=uint32_t(dt+1)|(lower?0x80000000u:0);return;}
    U gap=dt+1-(word&0x7fffffffu);
    ++total; twice+=lower&&(word>>31);sum+=gap;largest=max(gap,largest);
    if (gap>=hist.size()) hist.resize(gap*2);
    ++hist[gap];
  }
  U quantile(unsigned pct) const {
    U n=0;
    for (U i=0;i<hist.size();++i) {n+=hist[i];if(n*100>=total*pct)return i;}
    throw runtime_error("Gap count");
  }
};
struct RStats {
  U groups=0,grants=0,results=0,ranks=0, checks=0,misses=0,first_misses=0,store_bytes=0,key_bytes=0;
  U peak_fifo=0, peak_pending=0, first_checks=0, regular_merges=0, final_merges=0;
  void add(const ScanStats& x) {
    assert(x.issued==x.groups&&x.admitted==x.groups&&x.grants==x.results);
    assert(x.grants==128*x.groups&&x.stage_reads==x.groups*9&&x.final_merges==8);
    assert(x.store_requests==512&&x.setup_requests==1152&&x.store_bytes==16384);
    groups+=x.groups;grants+=x.grants;results+=x.results;ranks+=x.ranks;
    checks+=x.checks;misses+=x.misses;first_misses+=x.first_misses;
    first_checks+=x.first_checks;
    regular_merges+=x.regular_merges;final_merges+=x.final_merges;
    key_bytes+=x.key_bytes;store_bytes+=x.store_bytes;
    peak_fifo=max<U>(peak_fifo,x.peak_fifo);peak_pending=max<U>(peak_pending,x.peak_pending);
  }
};
int main(int argc,char**argv) {
  if (argc < 10)
    throw runtime_error("Expected H_k fixture clocks consumer_ms efficiency latency waves dense output [--serial] [--no-overlap] [--slots N] [--disjoint-key] [--launch-credit N] [--panels N] [--registers N]");
  bool serial = false, disjoint_key = false, no_overlap = false;
  constexpr U launch = 5501, admission = 1337;
  U launch_credit = launch;
  unsigned panels = 2, regs = 168, slots = 6;
  for (int i=10; i<argc; ++i) {
    string arg=argv[i];
    if (arg=="--serial") serial=true;
    else if (arg=="--no-overlap") no_overlap=true;
    else if (arg=="--slots" && i+1<argc) slots=stoul(argv[++i]);
    else if (arg=="--disjoint-key") disjoint_key=true;
    else if (arg=="--launch-credit" && i+1<argc) launch_credit=stoull(argv[++i]);
    else if (arg=="--panels" && i+1<argc) panels=stoul(argv[++i]);
    else if (arg=="--registers" && i+1<argc) regs=stoul(argv[++i]);
    else throw runtime_error("Unsupported argument: "+arg);
  }
  unsigned k=stoul(argv[1]);
  if (k!=128 && k!=256 && k!=512) throw runtime_error("Expected 128, 256 or 512 Ki tokens");
  unsigned H=k*1024U;
  Batch data(H,argv[2],argv[3],stod(argv[4]),launch_credit);
  double eff=stod(argv[5]), latency=stod(argv[6]);
  unsigned limit=stoul(argv[7]);
  bool dense=stoul(argv[8])!=0;
  if (!limit || limit>26 || !regs) throw runtime_error("Invalid replay configuration");
  Cache l2(eff,latency), reference_cache(eff,latency);
  AttStats reference_stats;
  WaveMetrics aggregate;
  U control_release=0, calibrated_origin=launch, calibrated_output=0;
  U calibrated_overrun=0, calibrated_consumer_sum=0, native_sum=0;
  U exposed_read=0, exposed_consumer=0, concurrent=0;
  Counts key,setup,stores;
  Gap gap(H);
  AttStats att;
  RStats sums;
  auto grid=b32_schedule(8);
  assert(grid.size()==26);
  Wave control(grid,8,slots,panels,regs);
  array<unsigned,B*Q> seen{},used{};
  U origin=launch,first_grant=~U(0),last_output=0,first_key=~U(0);
  U ids=0, nscans=0, ncons=0, active_overrun=0, scan_sum=0, cons_sum=0, sync_sum=0;
  U expected_shared=0, compulsory=0, score_sum=0, score_elements=0;
  auto started=chrono::steady_clock::now();
  ofstream out(argv[9]);
  if(!out)throw runtime_error("Open result");
  out<<setprecision(12)<<"{\"H\":"<<H<<",\"efficiency\":"<<eff<<",\"latency\":"<<latency
      <<",\"peer_feedback\":false,\"rows\":8,\"sms\":170,\"clock_scale\":"<<data.scale
      <<",\"consumer_ms\":"<<stod(argv[4])<<",\"launch_credit\":"<<launch_credit
      <<",\"panels\":"<<panels<<",\"registers\":"<<regs
      <<",\"allocation\":"<<control.allocation()<<",\"slots\":"<<slots
      <<",\"no_overlap\":"<<(no_overlap?"true":"false");
  if (disjoint_key) out<<",\"disjoint_key\":true";
  out<<",\"waves\":[";
  for(unsigned w=0;w<limit;++w) {
    auto readers=make_unique<Reader[]>(SM);
    auto consumers=make_unique<Consumer[]>(SM);
    auto wheel=make_unique<Wheel>();
    WaveMetrics metrics;
    U accept=origin+admission-1;
    U begin=consumer_open(origin,admission,control.scheduled(0));
    unsigned pending=0, scans=0,cons=0;
    U max_read=begin,max_cons=begin,max_rank=begin;
    Counts prev=key;
    U gprev=sums.groups,missprev=sums.misses;
    array<U,32> union_sectors{};
    gap.clear();
    for (unsigned j=0;j<SM;++j) {
      const auto& a=grid[w][j];
      if (a.role==3) continue;
      assert(a.pair==85*w+j/2);
      unsigned req=a.pair%32;
      U row=first_row(a.pair,j);
      U pos=H-Q+row%Q;
      U C=H/4;
      U visible=(pos+8)/4;
      U n=(visible/16)*34+2*(visible%16)+((visible%16)+7)/8;
      if (!(j%2)) expected_shared+=n;
      union_sectors[req]=max(union_sectors[req],n);
      for(int i=0;i<8;++i) {
        assert(!seen[row+i]++);
        score_elements+=(pos+i+1)/4;
      }
      Descriptor d{control.generation(),req,0,1,KEY+req*C*68,IQ+row*4096,IS+row*256,
                   IW+row*256,ID+row*2048,2048,pos,a.pair,a.peer,unsigned(C),8,8,slots,0,a.role,0};
      control.submit(j,control.scratch(),d);
    }
    for (U n:union_sectors)compulsory+=n;
    control.tick();
    for(unsigned j=0;j<SM;++j) {
      if(control.scheduled(j)) {
        assert(control.submission(j)==Status::success);
        auto& r=readers[j];
        auto& d=control.descriptor(j);
        r.first=d.key;
        r.previous=begin;
        Scores::binding=&data.ids[(d.output-ID)/4];
        r.main.start(d,j,origin,accept,false);
        assert(r.main.peer_final());
        wheel->schedule(j,begin); ++scans;++pending;
      }
      if(control.consumer(j)) {
        assert(w>0&&grid[w-1][j].role!=3);
        int row=first_row(grid[w-1][j].pair,j);
        for (int i=0;i<8;++i)assert(seen[row+i]&&!used[row+i]++);
        assert(cons==j);  // One contiguous active prefix in this schedule.
        ++cons;
      }
    }
    nscans+=scans;ncons+=cons;
    U consumer_start=begin;
    future<ControlWave> reference;
    auto open_consumers=[&](U epoch,unsigned submissions) {
      consumer_start=consumer_open(epoch,admission,cons<=submissions && submissions);
      for (unsigned j=0;j<cons;++j) {
        U start=consumer_open(epoch,admission,j<submissions);
        consumers[j].init(data,w-1,j,start,att);
        wheel->schedule(SM+j,start);
        ++pending;
      }
      // The independent cache remains warm. Preserve time ordering if the
      // previous reference wave released later than the joint wave.
      U ref_origin=max(epoch,control_release);
      reference=async(serial || !cons ? std::launch::deferred : std::launch::async,
                      [&data,&reference_cache,&reference_stats,w,cons,submissions,ref_origin,admission] {
        return run_control(data,reference_cache,reference_stats,w,cons,submissions,ref_origin,admission);
      });
    };
    bool deferred=no_overlap && scans && cons;
    if (!deferred) open_consumers(origin,scans);
    const uint8_t zeros[32]{};
    for (U now=origin;pending;++now) {
      if (now-origin>100000000)throw runtime_error("Deadlock");
      wheel->process(now,[&](unsigned j)->U{
        if (j>=SM) {
          auto& c=consumers[j-SM];
          U when=c.step(data,l2,now,att);
          if (!when) {max_cons=max(max_cons,c.done);--pending;}
          return when;
        }
        auto& r=readers[j];
        auto& m=r.main;
        auto& q=r.replies;
        // State after the previous visit persists through skipped idle edges.
        metrics.queue.account(now-r.previous,m.queued(),m.pending());
        r.previous=now;
        m.tick(now);
        r.observe(now);
        if (!q.empty() && q.top().first<=now) {
          if (m.reply(q.top().second,zeros)) q.pop();
          else ++metrics.queue.blocked;
        }
        if(const Request* req=m.request()) {
          auto a=req->address;
          bool k=a>=KEY&&a<2*slab;
          // A different tag namespace for each reader removes cross-reader
          // and cross-wave reuse without changing partition or set routing.
          U physical = a;
          if (k && disjoint_key) {
            physical |= U(w * SM + j + 1) << 50;
            assert(Cache::partition(physical)==Cache::partition(a));
            assert(Cache::set_index(physical)==Cache::set_index(a));
          }
          auto reply=l2.access(now,physical,req->store);
          (k?key:req->store?stores:setup).add(reply.outcome);
          if(reply.outcome!=Outcome::Retry) {
            if (k) {
              first_key=min(first_key,now);
              gap.add(j,now-begin,(a-r.first)/32,reply.outcome==Outcome::Forward);
            } else if(req->store) {
              assert(a>=ID&&a<ID+32768ull*2048&&req->size==32);
              assert(!memcmp(req->data,&data.ids[(a-ID)/4],32));
              ids+=8;
            }
            q.emplace(reply.ready,req->token);
            m.accepted();
          }
        }
        assert(!m.failed()&&!m.held()&&m.pending()==q.size());
        if (m.done()) {
          assert(q.empty()&&m.drained());
          sums.add(m.stats());
          first_grant=min(first_grant,m.stats().first_grant);
          r.fence=now;
          max_rank=max(max_rank,m.stats().last_rank);
          if (now>max_read) {
            max_read=now;
            const auto& stats=m.stats();
            assert(stats.last_rank<=stats.selector_done && stats.selector_done<=now);
            metrics.selector_tail=stats.selector_done-stats.last_rank;
            metrics.export_tail=now-stats.selector_done;
          }
          control.published(j);--pending;
          return 0;
        }
        return m.wake(q.empty()?~U(0):q.top().first,dense);
      });
      if (!pending && deferred) {
        // In P2 even consumer-only CTAs wait for the last publication.
        // No second admission is due after this explicit gate.
        assert(now==max_read);
        open_consumers(now+1,0);
        deferred=false;
      }
    }
    for (unsigned j=0;j<SM;++j)for (unsigned k=0;k<12;++k)control.arrive(j,k,w+1);
    control.tick();
    assert(control.sync()==Status::success);
    U finish=max(max_read,max_cons);
    U barrier=cons?max<U>(1,data.barrier[w-1]):1;
    ControlWave ref=reference.get();
    control_release=ref.end+barrier;
    U max_nominal=begin, corrected=begin;
    for (unsigned j=0; j<SM; ++j) {
      const Reader& r=readers[j];
      if (r.fence) metrics.scan_sm_cycles+=r.fence-begin;
      if (!control.consumer(j)) continue;
      const Consumer& c=consumers[j];
      assert(c.first_input>=c.start_cycle && c.first_input<c.done);
      assert(c.done>=c.start_cycle+c.nominal && ref.active[j]>=c.nominal);
      // Subtract each CTA's own model-only response extension before the
      // critical CTA is selected. This retains switches in critical ordinal.
      corrected=max(corrected,corrected_end(c.start_cycle,c.done,c.nominal,ref.active[j]));
      max_nominal=max(max_nominal,c.start_cycle+c.nominal);
      metrics.consumer_sm_cycles+=c.done-c.start_cycle;
      metrics.attention_sm_cycles+=c.done-c.first_input;
      if (!r.fence) continue;
      metrics.overlap_sm_cycles+=overlap(begin,r.fence,c.start_cycle,c.done);
      metrics.attention_overlap_sm_cycles+=overlap(begin,r.fence,c.first_input,c.done);
      metrics.service.filter(r.attempts,c.first_input,c.done);
    }
    assert(metrics.queue.cycles==metrics.scan_sm_cycles);
    aggregate.add(metrics);
    U adjusted_end=calibrated_origin+(corrected-origin);
    U adjusted_scan=calibrated_origin+(max_read-origin);
    U adjusted_release=max(adjusted_end,adjusted_scan)+barrier;
    if (cons) {
      last_output=max_cons;
      calibrated_output=adjusted_end;
      if (max_read>max_cons) active_overrun+=max_read-max_cons;
      if (max_read>corrected) calibrated_overrun+=max_read-corrected;
    }
    if (cons) {
      assert(max_cons>=consumer_start && corrected>=consumer_start && max_nominal>=consumer_start);
      cons_sum+=max_cons-consumer_start;
      calibrated_consumer_sum+=corrected-consumer_start;
      native_sum+=max_nominal-consumer_start;
    }
    if (scans) {
      assert(begin<max_rank && max_rank<=max_read);
      score_sum+=max_rank-begin;
      scan_sum+=max_read-begin;
    }
    sync_sum+=barrier;
    U shared=scans && cons ? overlap(begin,max_read,consumer_start,max_cons) : 0;
    concurrent+=shared;
    exposed_read+=scans?max_read-begin-shared:0;
    exposed_consumer+=cons?max_cons-consumer_start-shared:0;
    if (w)out<<",";
    out<<"{\"wave\":"<<w+1<<",\"scans\":"<<scans<<",\"consumers\":"<<cons
       <<",\"origin\":"<<origin<<",\"begin\":"<<begin<<",\"scan_end\":"<<max_read
       <<",\"score_end\":"<<max_rank
       <<",\"consumer_begin\":"<<consumer_start<<",\"consumer_end\":"<<max_cons<<",\"barrier\":"<<barrier
       <<",\"release\":"<<finish+barrier<<",\"key_hit\":"<<key.h-prev.h
       <<",\"key_merge\":"<<key.m-prev.m<<",\"key_forward\":"<<key.f-prev.f
       <<",\"groups\":"<<sums.groups-gprev<<",\"misses\":"<<sums.misses-missprev
       <<",\"control_origin\":"<<ref.origin<<",\"control_end\":"<<ref.end
       <<",\"nominal_consumer_end\":"<<max_nominal
       <<",\"calibrated_origin\":"<<calibrated_origin
       <<",\"calibrated_consumer_end\":"<<adjusted_end
       <<",\"calibrated_scan_end\":"<<adjusted_scan
       <<",\"calibrated_release\":"<<adjusted_release
       <<",\"overlap_cycles\":"<<shared;
    metrics.emit(out);
    out<<"}"<<flush;
    calibrated_origin=adjusted_release;
    origin=finish+barrier;
    auto seconds=chrono::duration<double>(chrono::steady_clock::now()-started).count();
    cout<<"H="<<H/1024<<" wave="<<w+1<<" active="<<scans<<"/"<<cons<<" read="<<(scans?max_read-begin:0)
        <<" consume="<<(cons?max_cons-consumer_start:0)<<" key="<<key.n()<<" forward="<<key.f
        <<" wall="<<fixed<<setprecision(1)<<seconds<<endl;
    if(w<25) {if(!control.advance())throw runtime_error("Generation did not advance");}
  }
  assert(gap.total==expected_shared);
  if (disjoint_key) {
    assert(key.n()==key.f && gap.twice==expected_shared);
    compulsory=key.n();
  }
  assert(sums.first_checks==sums.groups && sums.checks==sums.groups+sums.misses);
  assert(aggregate.service.checks<=sums.checks && aggregate.service.misses<=sums.misses);
  assert(aggregate.service.first_checks<=sums.first_checks);
  assert(aggregate.service.first_misses<=sums.first_misses);
  assert(aggregate.attention_overlap_sm_cycles<=aggregate.overlap_sm_cycles);
  assert(l2.dram_reads()==key.f+setup.f+att.kv.f+att.misc.f);
  if(limit==26) {
    for(int i=0;i<B*Q;++i) assert(seen[i]==1&&used[i]==1);
    assert(nscans==4096&&ncons==4096&&ids==32768*512&&att.maps==32768&&att.passes==65536);
  }
  assert(reference_stats.maps==att.maps && reference_stats.passes==att.passes);
  assert(reference_stats.kv.n()==att.kv.n() && reference_stats.misc.n()==att.misc.n());
  assert(reference_stats.writes.n()==att.writes.n());
  assert(scan_sum==exposed_read+concurrent && cons_sum==exposed_consumer+concurrent);
  out<<"]";
  aggregate.emit(out);
  reference_stats.kv.emit(out,"control_kv");
  reference_stats.writes.emit(out,"control_attention_stores");
  reference_stats.misc.emit(out,"control_attention_other");
  key.emit(out,"key");setup.emit(out,"setup");stores.emit(out,"ids");
  att.kv.emit(out,"kv");att.writes.emit(out,"attention_stores");att.misc.emit(out,"attention_other");
#define FIELD(n,x) out<<",\"" #n "\":"<<(x)
  FIELD(k64_dispatch_sm_cycles,4*sums.grants);
  FIELD(native_k64_grants,0);
  FIELD(attention_dispatch_floor_sm_cycles,110080*att.maps);
  FIELD(score_sum,score_sum); FIELD(score_elements,score_elements);
  FIELD(first_checks,sums.first_checks);
  FIELD(regular_merges,sums.regular_merges); FIELD(final_merges,sums.final_merges);
  FIELD(calibrated_release,calibrated_origin); FIELD(calibrated_last_output,calibrated_output);
  FIELD(calibrated_first_grant,first_grant); FIELD(calibrated_consumer_sum,calibrated_consumer_sum);
  FIELD(calibrated_scan_overrun,calibrated_overrun); FIELD(nominal_consumer_sum,native_sum);
  FIELD(overlap_cycles,concurrent); FIELD(exposed_scan_cycles,exposed_read);
  FIELD(exposed_consumer_cycles,exposed_consumer);
  FIELD(control_dram_reads,reference_cache.dram_reads());
  FIELD(control_dram_writes,reference_cache.dram_writes());
  FIELD(control_stall_sum,reference_stats.stalls);
  FIELD(groups,sums.groups);FIELD(grants,sums.grants);FIELD(results,sums.results);FIELD(ranks,sums.ranks);
  FIELD(checks,sums.checks);FIELD(misses,sums.misses);FIELD(first_misses,sums.first_misses);
  FIELD(peak_fifo,sums.peak_fifo);FIELD(peak_pending,sums.peak_pending);
  FIELD(key_useful_bytes,sums.key_bytes);FIELD(id_bytes,sums.store_bytes);FIELD(id_elements,ids);
  FIELD(paired_sectors,gap.total);FIELD(paired_double_forward,gap.twice);
  FIELD(gap_median,gap.quantile(50));FIELD(gap_95,gap.quantile(95));FIELD(gap_max,gap.largest);
  FIELD(gap_mean,double(gap.sum)/gap.total);FIELD(wave_unique_key_sectors,compulsory);
  FIELD(dram_reads,l2.dram_reads());FIELD(dram_writes,l2.dram_writes());
  FIELD(scans,nscans);FIELD(consumers,ncons);FIELD(maps,att.maps);FIELD(passes,att.passes);
  FIELD(first_key,first_key);FIELD(first_grant,first_grant);FIELD(last_output,last_output);
  FIELD(release,origin);FIELD(scan_sum,scan_sum);FIELD(consumer_sum,cons_sum);
  FIELD(barrier_sum,sync_sum);FIELD(consumer_stall_sum,att.stalls);FIELD(scan_overrun,active_overrun);
  out<<"}\n";
  out.close();
  if (!out) throw runtime_error("Failed to write replay result");
}
