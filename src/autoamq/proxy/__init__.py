"""Pure PyTorch On-the-Fly RTN Proxy and Block-wise Streaming Evaluator."""

from autoamq.proxy.evaluator import (
    CapturedStreamingContext,
    LayerCallTemplate,
    OnTheFlyProxyEvaluator,
    SafetensorsBlockLoader,
)
from autoamq.proxy.logits import TopKReferenceCache, compute_topk_jsd
from autoamq.proxy.rtn import (
    get_rtn_kernel,
    quantize_weight_with_params,
    register_rtn_kernel,
    rtn_fake_quant_activation,
    rtn_fake_quant_weight,
)

__all__ = [
    "CapturedStreamingContext",
    "LayerCallTemplate",
    "OnTheFlyProxyEvaluator",
    "SafetensorsBlockLoader",
    "TopKReferenceCache",
    "compute_topk_jsd",
    "get_rtn_kernel",
    "quantize_weight_with_params",
    "register_rtn_kernel",
    "rtn_fake_quant_activation",
    "rtn_fake_quant_weight",
]
