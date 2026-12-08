"""Recompute every rank with FP32 FMA and run the model's stable radix merges."""
from pathlib import Path
import ctypes as ct
import hashlib
import json
import sys
import numpy as np
import torch
import batch
import reference

if not __debug__:
    raise RuntimeError("The selector check requires Python assertions")

@torch.inference_mode()
def main(h,base,dest):
    torch.backends.cuda.matmul.allow_tf32=False
    m=json.loads((base/'manifest.json').read_text())
    b=batch.Batch(32,h*1024,713,rows=1024,compact=True)
    assert b.fixture_fingerprints()==m['identity']['fixture_sha256']
    _,weights=b.prepare()
    assert weights.dtype==torch.float32 and weights.is_contiguous()
    native=ct.CDLL(str(Path('rank.so').resolve()))
    P=ct.c_void_p;I=ct.c_int
    native.make_ranks.argtypes=[P,P,P,I,I,P]
    native.make_ranks.restype=I
    native.select_ranks.argtypes=[P,P,I,P,P,P,P,P]
    native.select_ranks.restype=I
    target=np.fromfile(base/'ids.bin',dtype='<i4').reshape(32,1024,512)
    result=np.empty_like(target)
    step=(1<<26)//(64*b.nkeys)
    max_bound=0
    for i in range(32):
        r=slice(i*1024,(i+1)*1024)
        s=slice(i*b.nkeys,(i+1)*b.nkeys)
        q=reference.dequant_index(b.q_index[r],b.qs[r])
        k=reference.dequant_index(b.k[s],b.ks[s])
        def quantum(scale):
            return (scale.amin(-1).double()-128).exp2()
        bound=int((q.abs().sum(-1)/quantum(b.qs[r])).amax()*(k.abs().amax(-1)/quantum(b.ks[s])).amax())
        assert bound==m['correctness'][i]['index_arithmetic']['max_integer_partial_bound'] and bound<=2**24
        max_bound=max(bound,max_bound)
        q=q.float()
        k=k.float()
        ranks=torch.empty((1024,b.nkeys),dtype=torch.int32,device='cuda')
        for lo in range(0,1024,step):
            sl=slice(lo,lo+step)
            dots=(q[sl]@k.T).contiguous()
            assert dots.shape==(step,64,b.nkeys)
            assert native.make_ranks(dots.data_ptr(),weights[r][sl].data_ptr(),ranks[sl].data_ptr(),
                                     step,b.nkeys,torch.cuda.current_stream().cuda_stream)==0
        assert (ranks!=0).all().item()
        host=ranks.cpu().numpy()
        arrays=[x.contiguous().cpu().numpy() for x in (b.q_index[r],b.qs[r],weights[r],b.k[s],b.ks[s])]
        errors=native.select_ranks(host.ctypes.data,result[i].ctypes.data,b.nkeys,*[a.ctypes.data for a in arrays])
        assert errors==0,('K64 reference mismatch',i,errors)
        wrong=int((result[i]!=target[i]).sum())
        assert wrong==0,('Top-512 mismatch',i,wrong)
        print(h,i+1,'/32 fused scores and stable radix passed',flush=True)
    digest=hashlib.sha256(result).hexdigest()
    assert digest==m['tensors']['ids']['sha256']
    out=dict(status='ok',length=h*1024,queries=32768,valid_ranks=m['causal_scores'],maximum_integer_bound=max_bound,
             sampled_two_k64_ranks=4*32768,packed_reference_mismatches=0,selected_ids=result.size,
             ids_sha256=digest,selector_mismatches=0,environment=reference.metadata())
    dest.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    main(int(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]))
