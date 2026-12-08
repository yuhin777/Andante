"""Integrate a Key traffic probe into the two IO warps unused for the 64-entry tile."""
from panel import main, edit
from pathlib import Path
import sys

arm, = sys.argv[1:]
if arm not in ("stream", "aligned"):
    raise ValueError("Expected stream or aligned layout")

main()
s=Path('panel.cu').read_text()
start=s.index('// Shared MG implementation',s.index('struct PanelPtrs'))
end=s.index('namespace {\nstruct AttnPlan',start)
body=s[start:end].replace('single_panel_','joint_')
# Preserve 384-thread CTA startup and register redistribution. Only 64 IO
# threads produce KV addresses. Redeploy 64 other threads for the load probe.
body=body.replace('StoreHandoff<6, 7, IO_THREADS,','StoreHandoff<6, 7, 64,')
body=edit(body,'::KvFree<IO_THREADS, MATH_THREADS>', '::KvFree<64, MATH_THREADS>',2)
body=edit(body,'const PrefillColdParams& cold) {','const PrefillColdParams& cold, Probe probe) {')
body=edit(body,'const PrefillColdParams cold) {','const PrefillColdParams cold, Probe probe) {')
body=edit(body,'attn_sink, cold);','attn_sink, cold, probe);')
body=edit(body,'  constexpr bool H32_FP8_SINGLE =','''  init_probe(smem_raw,probe);
  constexpr bool H32_FP8_SINGLE =''')
body=body.replace('    const int32_t* idx_base = indices','''    if (io_tid>=64) {
      run_probe(smem_raw,probe,io_tid-64);
      return;
    }
    const int32_t* idx_base = indices''',1)
# Reuse the native parameter packing from the identical panel launch.
launch=s[s.index('extern "C" int attn('):]
launch=launch[:launch.index('    return int(cudaLaunchKernel(')]
launch=edit(launch,'int attn(int variant,','int joint(int kind, int fan, const uint4* pool, unsigned* sums, unsigned long long* ticks,')
launch=edit(launch,'    auto [kernel, bytes] = plan_for(variant);','''    constexpr auto mt = ModelType::DSV4;
    constexpr auto md = QkComputeMode::BF16;
    auto kernel=reinterpret_cast<const void*>(joint_dual_kernel<4,mt,md,64,0,0,2>);
    const int bytes = fan==4 ? 94856 : 101000;
    Probe probe{pool,sums,ticks,kind,fan};''')
launch=edit(launch,'&cold};','&cold,&probe};')
launch+='''    cudaLaunchConfig_t config{};
    config.gridDim=dim3(65536); config.blockDim=dim3(384);
    config.dynamicSmemBytes=bytes; config.stream=stream;
    return int(cudaLaunchKernelExC(&config,kernel,args));
}
'''
Path('joint.cu').write_text(s+'\n'+Path(arm + '.cuh').read_text()+'\n'+body+launch)
