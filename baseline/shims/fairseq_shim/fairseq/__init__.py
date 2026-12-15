"""A three-function stand-in for fairseq, used only when fairseq is absent.

WHY THIS EXISTS
EdgeCape's `bias_attn.py` -- which the released checkpoint needs, since its
config sets use_bias_attn_module=True -- imports three things from fairseq, and
fairseq itself does not install on Python 3.11 (it builds C extensions against
an old setuptools and pins omegaconf/hydra versions that fight the rest of the
environment). Installing it is a day of yak-shaving for three small functions.

WHY A SHIM IS HONEST HERE, AND WHEN IT WOULD NOT BE
This package is put on PYTHONPATH **only if the real fairseq cannot be
imported**, so an environment that has fairseq uses fairseq. EdgeCape's own
source is never edited -- the baseline runs byte-identical to what the authors
published, which is the property that matters when the number goes in a paper.

Each function below is copied in behaviour from fairseq, not approximated:

  quant_noise(module, p, block_size) -- fairseq returns `module` unchanged when
      p <= 0, and every caller in EdgeCape leaves q_noise at its 0.0 default
      (bias_attn.py:37). For p > 0 this raises instead of guessing.
  FairseqDropout(p, module_name) -- F.dropout(x, p, training=self.training),
      i.e. nn.Dropout with a name attached.
  utils.softmax(x, dim, onnx_trace) -- F.softmax with dtype=torch.float32,
      which is why bias_attn.py names the result `attn_weights_float`.
"""
from . import utils  # noqa: F401

__version__ = '0.0.0+shim'
