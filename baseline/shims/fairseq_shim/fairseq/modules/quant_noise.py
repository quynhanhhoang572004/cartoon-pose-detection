def quant_noise(module, p, block_size):
    """fairseq.modules.quant_noise.quant_noise.

    fairseq's first statement is `if p <= 0: return module`, and every call site
    in EdgeCape leaves q_noise at the 0.0 default (bias_attn.py:37), so this is
    the identity in practice. Raise rather than guess if that ever changes --
    silently dropping quantisation noise would be a real difference in the
    baseline, not a packaging detail.
    """
    if p <= 0:
        return module
    raise NotImplementedError(
        'fairseq shim: quant_noise was called with p=%r. Install the real '
        'fairseq -- this stand-in only covers the p=0 path EdgeCape uses.' % (p,))
