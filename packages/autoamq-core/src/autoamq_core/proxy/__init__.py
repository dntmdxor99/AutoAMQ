"""Pure PyTorch / Triton On-the-Fly RTN Proxy, Scratch Buffer, and Block Streaming Evaluator."""

from autoamq_core.proxy.evaluator import OnTheFlyProxyEvaluator, SafetensorsBlockLoader
from autoamq_core.proxy.logits import TopKReferenceCache, compute_topk_jsd
from autoamq_core.proxy.rtn import (
    get_rtn_kernel,
    quantize_weight_with_params,
    register_rtn_kernel,
    rtn_fake_quant_activation,
    rtn_fake_quant_weight,
)
from autoamq_core.proxy.scratch import SingleScratchBuffer
from autoamq_core.proxy.triton_rtn import (
    is_triton_available,
    triton_fake_quant_activation,
    triton_fake_quant_weight,
)

__all__ = [
    "OnTheFlyProxyEvaluator",
    "SafetensorsBlockLoader",
    "SingleScratchBuffer",
    "TopKReferenceCache",
    "compute_topk_jsd",
    "get_rtn_kernel",
    "is_triton_available",
    "quantize_weight_with_params",
    "register_rtn_kernel",
    "rtn_fake_quant_activation",
    "rtn_fake_quant_weight",
    "triton_fake_quant_activation",
    "triton_fake_quant_weight",
]
