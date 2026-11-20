"""Causal query weighting for the live-row LLaDA Gaussian32 selector."""
from types import MethodType
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

CGATE = "cgate_v2_cti_r4"
CONF = "confidence_v2_cti_r4"
QUERY = (CGATE, CONF)


@triton.jit(do_not_specialize=["J", "TAU"])
def _weighted_v2(LM, MU, NU, BAD, W, KEEP, FALLBACK, J, TAU):
    head = tl.program_id(0)
    row, dim = tl.arange(0, 32), tl.arange(0, 32)
    idx = (head * J + J - 1) * 32 + row
    mass = tl.load(LM + idx)
    state = tl.load(MU + idx[:, None] * 32 + dim[None, :])
    norm = tl.maximum(tl.load(NU + head // 4), 1e-12)
    weight = tl.load(W + row)
    bad = tl.load(BAD + idx)
    tl.store(KEEP + head * J + J - 1, True)
    for tile in range(J - 1):
        idx = (head * J + tile) * 32 + row
        lm = tl.load(LM + idx)
        mu = tl.load(MU + idx[:, None] * 32 + dim[None, :])
        top = tl.maximum(mass, lm)
        combined = top + libdevice.log(libdevice.exp(mass - top) + libdevice.exp(lm - top))
        eta = libdevice.exp(lm - combined)
        diff = mu - state
        risk = eta * tl.sqrt(tl.sum(diff * diff, 1)) / norm
        take = tl.max(weight * risk, 0) >= TAU
        tl.store(KEEP + head * J + tile, take)
        state = tl.where(take, (1 - eta[:, None]) * state + eta[:, None] * mu, state)
        mass = combined
        bad |= tl.load(BAD + idx)
    tl.store(FALLBACK + head, tl.sum(bad.to(tl.int32), 0) != 0)


class History:
    """Read previous native calls. Recompute weights once per refresh across layers."""
    arm = None

    def clear(self):
        self.q = self.r = self.u = self.prev = self.top = self.prob = self.cached = None

    def capture(self, top, probability):
        if self.arm not in QUERY:
            return
        self.prob = probability.detach()
        if self.arm == CGATE:
            # Native final-round suppression can edit x0 in place.
            self.top = top.detach().clone()

    def observe(self, mask, transferred):
        if self.arm not in QUERY:
            return
        self.cached = None
        self.u = (1.0-self.prob.float()).clamp_min(0).sqrt()
        if self.arm == CGATE:
            accepted = (~mask) | transferred
            q = torch.ones_like(self.u) if self.q is None else self.q
            r = torch.zeros_like(self.u) if self.r is None else self.r
            stay = (r + 1.0) * accepted.float()
            self.q = .65*q + .35*(~accepted).float()
            self.r = stay if self.prev is None else torch.where(self.top != self.prev, 0., stay)
            self.prev = self.top
        self.observed += 1

    def weights(self, device):
        if self.cached is None:
            if self.u is None:
                self.cached = torch.full((32,),4.,device=device)
            elif self.arm == CONF:
                self.cached = (1. + 3.*self.u).clamp(1.,4.)
            else:
                gain = 1. - torch.exp(-self.r/2.5)
                self.cached = (1. + 3.*(1.-gain*(1.-self.q)*(1.-self.u))).clamp(1.,4.)
        return self.cached


def instrument(model, followup, history):
    native = model._joint_decode_block.__func__
    observed, receipt = followup.add_observers(native, [
        ('neg_inf = torch.full_like(p0, -float("inf"))', '_observe_prediction(x0, p0)'),
        ('seen_block_results.add(tuple(blk.tolist()))', '_observe_decision(mask_index, mt2_index)')],
        {"_observe_prediction":history.capture, "_observe_decision":history.observe})
    model._joint_decode_block = MethodType(observed, model)
    return receipt


def attach(adapter, history, selectors):
    r = adapter.rt
    reset, block, edit = r.reset, r.block, r.invalidate
    original, finish = adapter.select, adapter.finish

    def reset_request():
        reset()
        history.arm = adapter.arm
        history.observed = 0
        history.clear()

    def reset_canvas(start, end):
        block(start,end)
        history.clear()

    def reset_edit():
        edit()
        history.clear()

    def select(q,k,v,layer,scale):
        if adapter.arm not in QUERY:
            return original(q,k,v,layer,scale)
        assert q.shape[2]==32
        w = adapter.event("query_weights",history.weights,q.device)
        sketch, norms, n = adapter.event("projection",adapter.project,v,layer)
        tiles = (k.shape[2]+63)//64
        if not adapter.optimized:
            stats=adapter.base.statistics_cuda(q,k,sketch,norms,scale,tiles)
            weight=torch.nn.functional.pad(w,(0,96),value=1.).expand(16,-1).contiguous()
            must=torch.zeros((16,tiles),device=q.device,dtype=torch.bool)
            must[:,-1]=True
            keep=selectors.current_tile_cgate_cuda(stats,adapter.parameter,must,torch.zeros_like(must),weight)[0]
            return keep,stats.invalid.any((1,2)),n
        stats=adapter.event("discovery_qk_pv32",adapter.kernels.summaries,q,k,sketch,scale,adapter.workspace)
        keep=torch.empty((16,tiles),dtype=torch.bool,device=q.device)
        bad=torch.empty(16,dtype=torch.bool,device=q.device)
        _weighted_v2[(16,)](stats.log_mass,stats.mean,norms,stats.invalid,w,keep,bad,tiles,adapter.parameter,num_warps=4)
        bad=bad | ~torch.isfinite(norms.repeat_interleave(4))
        return keep | bad[:,None],bad,n

    def finish_request():
        counts, blocks = finish()
        if adapter.audit and adapter.arm in QUERY:
            counts["query_observed_calls"] = history.observed
            counts["discovery_pv_pairs"] = counts["discovery_qk_pairs"]
            assert history.observed==counts["denoising_forwards"]
        return counts, blocks

    r.reset,r.block,r.invalidate = reset_request,reset_canvas,reset_edit
    adapter.select,adapter.finish = select,finish_request
