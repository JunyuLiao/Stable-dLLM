"""New variant adapters; pinned numerical runtime and native samplers stay intact."""
from __future__ import annotations

import ast
import copy
import hashlib
import inspect
import math
import textwrap
import types

import torch


class NativeCgate:
    """Prior-completed-call C-gate state. No token choices or sampler writes."""
    def __init__(self):
        self.audit = {"completed_calls": 0, "first_calls": 0, "structural_resets": 0,
                      "accepted": 0, "renoised": 0, "top1_flips": 0}
        self.clear()

    def clear(self):
        self.q = self.r = self.u = self.previous_top = self.weights = None

    def begin(self, length, device):
        if self.q is None:
            self.weights = torch.full((1, length), 4.0, device=device)
            self.audit["first_calls"] += 1
        else:
            if self.q.shape != (1, length):
                raise ValueError("C-gate history no longer matches canvas positions")
            g = 1.0 - torch.exp(-self.r / 2.5)
            self.weights = (1.0 + 3.0 * (1.0 - g * (1.0 - self.q) * (1.0 - self.u))).clamp(1.0, 4.0)
        return self.weights

    def observe(self, top, probability, accepted):
        top, probability, accepted = (x.reshape(1, -1).detach() for x in (top, probability, accepted))
        probability = probability.float()
        accepted = accepted.bool()
        if top.shape != probability.shape or top.shape != accepted.shape:
            raise ValueError("native sampler observations have mismatched coordinates")
        q = torch.ones_like(probability) if self.q is None else self.q
        r = torch.zeros_like(probability) if self.r is None else self.r
        flip = torch.zeros_like(accepted) if self.previous_top is None else top != self.previous_top
        self.q = 0.65 * q + 0.35 * (~accepted).float()
        self.r = torch.where(flip, torch.zeros_like(r), (r + 1.0) * accepted.float())
        self.u = (1.0 - probability).clamp_min(0).sqrt()
        self.previous_top = top.clone()
        self.audit["completed_calls"] += 1
        self.audit["accepted"] += int(accepted.sum())
        self.audit["renoised"] += int((~accepted).sum())
        self.audit["top1_flips"] += int(flip.sum())


def add_observer(function, after, callback, namespace):
    """Insert one expression after one exact native statement, with AST proof."""
    return add_observers(function, [(after, callback)], namespace)


def add_observers(function, sites, namespace):
    """Insert observational expressions; prove all other native AST is equal."""
    function = inspect.unwrap(function)
    source = textwrap.dedent(inspect.getsource(function))
    tree = ast.parse(source)
    targets = {ast.dump(ast.parse(after).body[0], include_attributes=False): ast.parse(callback).body[0]
               for after, callback in sites}
    matches = {key: 0 for key in targets}

    class Insert(ast.NodeTransformer):
        def visit(self, node):
            node = super().visit(node)
            if isinstance(node, ast.stmt):
                key = ast.dump(node, include_attributes=False)
                if key in targets:
                    matches[key] += 1
                    return [node, copy.deepcopy(targets[key])]
            return node

    changed = Insert().visit(copy.deepcopy(tree))
    if any(value != 1 for value in matches.values()):
        raise ValueError(f"expected one native observation site, found {matches}")
    inserted = {ast.dump(x, include_attributes=False) for x in targets.values()}

    class Remove(ast.NodeTransformer):
        def visit_Expr(self, node):
            return None if ast.dump(node, include_attributes=False) in inserted else node

    stripped = Remove().visit(copy.deepcopy(changed))
    if ast.dump(stripped, include_attributes=False) != ast.dump(tree, include_attributes=False):
        raise AssertionError("observation changed native sampler operations")
    ast.fix_missing_locations(changed)
    scope = dict(function.__globals__)
    scope.update(namespace)
    exec(compile(changed, "<native_observation_only>", "exec"), scope)
    receipt = {"original_sha256": hashlib.sha256(source.encode()).hexdigest(),
               "observed_ast_sha256": hashlib.sha256(ast.dump(changed, include_attributes=False).encode()).hexdigest(),
               "callbacks": sum(matches.values()), "stripped_ast_identical": True}
    return scope[function.__name__], receipt


def install_blasst(harness, base_runtime, blasst, selectors, cti):
    runtime = blasst.install(harness, base_runtime)
    if not cti:
        return runtime
    runtime.arm = selectors.BLASST_CTI_ARM
    # Install uses its module's selector; this module is loaded privately in a
    # single model worker, and no historical execution source is modified.
    blasst.select_maxima = selectors.blasst_cti_select
    # Replace only the first-support assertion in a private in-memory method.
    function = type(runtime).attention
    src = textwrap.dedent(inspect.getsource(function))
    old = "torch._assert_async((keep|~mandatory).all()&keep[:,0].all(),'BLASST first/current support missing')"
    new = "torch._assert_async((keep|~mandatory).all(),'BLASST CTI current support missing')"
    if src.count(old) != 1:
        raise AssertionError("unknown pinned BLASST support assertion")
    scope = dict(function.__globals__, block_maxima=blasst.block_maxima,
                 select_maxima=selectors.blasst_cti_select)
    exec(compile(src.replace(old, new), "<blasst_cti_support>", "exec"), scope)
    runtime.attention = types.MethodType(scope[function.__name__], runtime)
    return runtime


def install_cgate(harness, attention, selectors):
    """Observe native decisions and multiply row risk before Q128 reduction."""
    gate = NativeCgate()
    harness.cgate = gate
    receipts = {}
    if harness.key == "llada22":
        native = harness.model._joint_decode_block.__func__
        prediction = {}
        def capture(top, probability):
            prediction.update(top=top.detach().clone(), p=probability.detach().clone())
        def observe(accepted):
            gate.observe(prediction['top'], prediction['p'], accepted)
        observed, receipts["joint_observer"] = add_observers(native, [
            ('neg_inf = torch.full_like(p0, -float("inf"))', '_cgate_capture(x0, p0)'),
            ('seen_block_results.add(tuple(blk.tolist()))', '_cgate_observe((~mask_index) | mt2_index)')],
            {"_cgate_capture": capture, "_cgate_observe": observe})
        harness.model._joint_decode_block = types.MethodType(observed, harness.model)
    harness.install()
    runtime = harness.runtime
    reset, block, invalidate, begin = runtime.reset, runtime.block, runtime.invalidate, runtime.begin_forward

    def request_reset():
        reset()
        gate.audit = {k: 0 for k in gate.audit}
        gate.clear()

    def canvas(start, end):
        block(start, end)
        gate.clear()

    def edited():
        invalidate()
        gate.audit["structural_resets"] += 1
        gate.clear()

    def before_forward():
        begin()
        gate.begin(runtime.block_end - runtime.block_start, next(harness.model.parameters()).device)

    runtime.reset, runtime.block, runtime.invalidate, runtime.begin_forward = request_reset, canvas, edited, before_forward
    if harness.key == "trado":
        sampler = harness.sampler
        distribution = {}

        def capture(probs, logits):
            top = logits.argmax(-1)
            p = probs.gather(-1, top[..., None]).squeeze(-1)
            distribution.update(top=top.detach(), p=p.detach())

        sampling, receipts["distribution_observer"] = add_observer(
            sampler.sample_with_temperature_topk_topp, "assert probs.dim() == 2",
            "_cgate_distribution(probs.reshape(*orig_shape, vocab_size), logits.reshape(*orig_shape, vocab_size))", {"_cgate_distribution": capture})
        sampler.sample_with_temperature_topk_topp = sampling

        def observe(accepted):
            gate.observe(distribution["top"], distribution["p"], accepted)

        generate, receipts["transfer_observer"] = add_observer(
            sampler.block_diffusion_generate.__wrapped__, "cur_x[transfer_index] = x0[transfer_index]",
            "_cgate_observe((~mask_index) | transfer_index)",
            {"_cgate_observe": observe, "sample_with_temperature_topk_topp": sampling})
        sampler.block_diffusion_generate = generate

    def weighted(stats, threshold, preserve, mandatory, held, sticky, row_weight=None):
        if not preserve or sticky != 0.0 or row_weight is not None:
            raise ValueError("C-gated V2-CTI requires preserve-mass and no other row policy")
        if gate.weights is None or stats.blocks != 1:
            raise ValueError("missing native C-gate rows or unexpected active canvas geometry")
        w = torch.ones((1, 128), device=stats.log_mass.device)
        w[:, :gate.weights.shape[1]] = gate.weights
        w = w.expand(stats.log_mass.shape[0], -1).contiguous()
        runtime.counts["cgate_current_tile_selection_layer_calls"] += 1
        return selectors.current_tile_cgate_cuda(stats, threshold, mandatory, held, w)

    attention.online_cuda = weighted
    harness.source_changes["native_cgate_observation"] = receipts
    return gate, receipts
