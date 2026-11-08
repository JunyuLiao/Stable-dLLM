"""Independent mask/consumer qualification before native refinement panels."""
import json,math
from pathlib import Path
from scripts import llada_refinement_campaign as c


def run(root):
    import torch
    p=c.verify(root);leaf=root/'qualification/attempt001';leaf.mkdir(parents=True,exist_ok=False)
    attention,worker,cti=c.modules('llada22');c.local('llada_refinement_hybrid_kernel')
    refine=c.local('llada_refinement_selectors');blasst=c.local('multi_model_blasst');sel=c.local('multi_model_followup_selectors')
    from experiments.numerical_qk_reuse.v31_value_selectors import statistics_reference,Stats
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    g=torch.Generator(device='cuda').manual_seed(20261108);cases=[]
    for nk in (64,192,511,2048,8191):
        q=torch.randn((1,4,7,128),device='cuda',dtype=torch.bfloat16,generator=g)
        k=torch.randn((1,1,nk,128),device='cuda',dtype=q.dtype,generator=g);v=torch.randn(k.shape,device='cuda',dtype=q.dtype,generator=g)
        matrix=torch.randn((1,128,32),device='cuda',generator=g)/32**.5
        z=(v[0].float()@matrix)[None];nu=v[0].float().square().sum(-1).mean(-1).sqrt();jt=(nk+63)//64
        scores=q[0].cpu().float()@k[0,0].cpu().float().T*128**-.5
        cpu=statistics_reference(scores,z[0].cpu(),nu.cpu(),jt)
        gpu=attention.statistics_cuda(q,k,z,nu,128**-.5,jt)
        padded=torch.full((4,128,jt*64),-math.inf);padded[:,:7,:nk]=scores
        maxima=padded.reshape(4,128,jt,64).amax(-1).transpose(1,2).contiguous()
        mx=blasst.block_maxima(q,k,128**-.5)
        mandatory=torch.zeros((4,jt),device='cuda',dtype=torch.bool);mandatory[:,-1]=True
        for name in ('retained','hybrid','hybrid_beta0','preserve'):
            for theta in (.01,.2,1.,2.):
                if name.startswith('hybrid'):
                    beta=0. if name.endswith('beta0') else 1.
                    keep=refine.hybrid_cuda(gpu,mx,math.log(theta),mandatory,beta=beta)[0]
                    expected=refine.reference(cpu,theta,mandatory.cpu(),maxima=maxima,hybrid_beta=beta)[0]
                    if beta==0:assert torch.equal(keep,sel.blasst_cti_select(mx,math.log(theta),mandatory))
                elif name=='retained':
                    keep,state,mass,_=refine.retained_cuda(gpu,theta,mandatory)
                    expected,cs,cm,_=refine.reference(cpu,theta,mandatory.cpu(),preserve=False)
                    torch.testing.assert_close(state.cpu(),cs,rtol=8e-4,atol=3e-5)
                    torch.testing.assert_close(mass.cpu(),cm,rtol=1e-4,atol=3e-5)
                else:
                    keep=cti.current_tile_cuda(gpu,theta,True,mandatory,torch.zeros_like(mandatory),0.)[0]
                    expected=refine.reference(cpu,theta,mandatory.cpu(),preserve=True)[0]
                assert torch.equal(keep.cpu(),expected),(name,nk,theta,'mask differs')
                lists=attention.v27_fa4.block_sparse_tensors(keep.reshape(1,4,1,jt))
                out=attention.v27_fa4.sparse_lists(q,k,v,lists,128**-.5)
                legal=keep.cpu().repeat_interleave(64,-1)[:,:nk]
                exact=(scores.masked_fill(~legal[:,None],-math.inf).softmax(-1)@v[0,0].cpu().float()).transpose(0,1)[None]
                error=float((out.cpu().float()-exact).norm()/exact.norm());assert error<.004
                cases.append(dict(method=name,keys=nk,threshold=theta,mask_mismatches=0,relative_l2=error))
    # Supplied statistics isolate ties, unsupported rows and invalid input.
    lm=torch.full((1,3,128),-math.inf);lm[:,:,:2]=0
    mu=torch.zeros(1,3,128,32);mu[:,0,0,0]=1
    mx=lm.clone();mandatory=torch.tensor([[False,False,True]])
    for missing in (False,True):
        mass=lm.clone()
        if missing:mass[:,-1,1]=-math.inf;mx[:,-1,1]=-math.inf
        s=Stats(mass,mu,torch.ones(1,128),torch.zeros_like(lm,dtype=torch.bool),3,1,1)
        sg=Stats(s.log_mass.cuda(),s.mean.cuda(),s.nu.cuda(),s.invalid.cuda(),3,1,1)
        for theta in (.5,1.,2.):
            assert torch.equal(refine.retained_cuda(sg,theta,mandatory.cuda())[0].cpu(),refine.reference(s,theta,mandatory,preserve=False)[0])
            assert torch.equal(refine.hybrid_cuda(sg,mx.cuda(),math.log(theta),mandatory.cuda())[0].cpu(),refine.reference(s,theta,mandatory,maxima=mx)[0])
        sg.invalid[0,0,0]=True
        assert refine.retained_cuda(sg,1e5,mandatory.cuda())[0].all()
        assert refine.hybrid_cuda(sg,mx.cuda(),12.,mandatory.cuda())[0].all()
    c.write(leaf/'kernel_receipt.json',dict(status='pass',cases=cases,adversarial_ties_padding_support_invalid=True,
        root_protocol_sha256=c.sha(root/'protocol.json')))
    # A fresh model process controls both benchmarks with explicit Flash SDPA.
    h,worker,adapter=c.harness(root,'allkept_fa4')
    for suite in c.CAPS:
        dest=leaf/suite;dest.mkdir()
        first=c.control_gate(root,h,worker,adapter,suite,dest)
        row=c.read(root/'private/data/llada22'/f'{suite}.json')[0]
        repeat,_=c.generate(h,worker,adapter,row,suite,42)
        for field in ('output_sha256','output_tokens','counts','finished'):assert repeat[field]==first[field],(suite,field)
        c.write(dest/'repeat.json',dict(status='pass',record=repeat))
    c.write(leaf/'final_complete.json',dict(status='pass',kernel_cases=len(cases),native_allkept_replays=4,
        root_protocol_sha256=c.sha(root/'protocol.json')))
