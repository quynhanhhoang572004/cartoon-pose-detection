import torch
import torch.nn.functional as F


def softmax(x, dim: int, onnx_trace: bool = False):
    # fairseq.utils.softmax, verbatim. The float32 cast is load-bearing:
    # bias_attn.py calls the result attn_weights_float and casts it back.
    if onnx_trace:
        return F.softmax(x.float(), dim=dim)
    return F.softmax(x, dim=dim, dtype=torch.float32)


def log_softmax(x, dim: int, onnx_trace: bool = False):
    if onnx_trace:
        return F.log_softmax(x.float(), dim=dim)
    return F.log_softmax(x, dim=dim, dtype=torch.float32)
