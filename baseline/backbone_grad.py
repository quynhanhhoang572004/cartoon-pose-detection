"""Run a training script with the model's backbone frozen or unfrozen.

    python baseline/backbone_grad.py off train.py --config ... --work-dir ...
    python baseline/backbone_grad.py on  train.py --config ... --work-dir ...

WHY EITHER ROW EXISTS
Our model and EdgeCape differ in TWO places at once, so the gap between them
cannot be attributed to either:

    ours      graph transformer head  +  backbone that adapts
    EdgeCape  skeleton head           +  backbone frozen by torch.no_grad()
                                         (EdgeCape.py:187)

A row where only ONE of those differs separates them. `off` builds it: it
handicaps OUR model the same way EdgeCape handicaps itself, which turns

    EdgeCape vs ours-frozen   into  head against head, features held equal
    ours-frozen vs ours       into  what adapting the features is worth

`on` is the mirror image, for EdgeCape. It answers a different and lesser
question -- whether their design survives adaptation at all -- and it costs the
objection that the thing measured is no longer EdgeCape. Prefer `off`: a
handicap we impose on ourselves needs no defence.

WHY A LAUNCHER AND NOT AN EDIT
Patching at runtime keeps both repos byte-identical to their commits, so the
difference between two rows is one function, announced on stdout when it is
applied. Neither default run imports this file.
"""
import os
import runpy
import sys

import torch

# (module, class) pairs, tried in order. Only one will import in a given repo --
# this file is run from inside either PoseAnything_ours or baseline/EdgeCape.
TARGETS = [
    ('EdgeCape.models.detectors.EdgeCape', 'EdgeCape'),
    ('models.models.detectors.pam', 'PoseAnythingModel'),
]


def _load_detector():
    errors = []
    for mod, name in TARGETS:
        try:
            return name, getattr(__import__(mod, fromlist=[name]), name)
        except Exception as exc:                       # noqa: BLE001
            errors.append(f'  {mod}.{name}: {exc}')
    # Print sys.path with the failure. Every way this goes wrong -- launcher run
    # from the wrong cwd, stale copy of this file, package never installed -- is
    # invisible from the message alone and obvious from the path.
    raise SystemExit('backbone_grad: no known detector importable here:\n'
                     + '\n'.join(errors)
                     + f'\n  cwd: {os.getcwd()}'
                     + '\n  sys.path[:4]: ' + repr(sys.path[:4]))


def _freeze(cls, name):
    """Wrap extract_features in no_grad -- EdgeCape's own mechanism, reused.

    Wrapping rather than reimplementing matters: our extract_features branches
    on backbone_type (pam.py:183), so a copied body would be a second
    implementation free to drift from the real one. The wrapper cannot drift,
    and it is the same no_grad EdgeCape applies to itself, not an imitation.
    """
    orig = cls.extract_features

    def extract_features(self, img_s, img_q):
        with torch.no_grad():
            return orig(self, img_s, img_q)

    cls.extract_features = extract_features
    print(f'[backbone_grad] {name}.extract_features wrapped in no_grad -- '
          'the backbone is frozen and gets no gradient', flush=True)


def _unfreeze(cls, name):
    """Drop the no_grad. Only EdgeCape needs this, and only by reimplementation:
    an outer wrapper cannot undo a no_grad written inside the function."""
    if name != 'EdgeCape':
        raise SystemExit(f'backbone_grad: `on` is only for EdgeCape; {name} '
                         'already trains its backbone, so there is nothing to '
                         'unfreeze (run it unpatched)')

    def extract_features(self, img_s, img_q):
        # EdgeCape.extract_features verbatim, minus `with torch.no_grad():`.
        # Same layer, same n, same reshape -- the forward VALUE is unchanged and
        # only the graph differs, which is the whole point.
        feature_q = self.encoder_query.get_intermediate_layers(
            img_q, n=1, reshape=True)[0]
        feature_s = [self.encoder_sample.get_intermediate_layers(
            img, n=1, reshape=True)[0] for img in img_s]
        return feature_q, feature_s

    cls.extract_features = extract_features
    print(f'[backbone_grad] {name}.extract_features rewritten without no_grad '
          '-- DINOv2 now receives gradients and is in the optimizer', flush=True)


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ('on', 'off'):
        raise SystemExit('usage: backbone_grad.py <on|off> <script.py> [args...]')
    mode, script = sys.argv[1], sys.argv[2]
    sys.argv = sys.argv[2:]                 # the script sees its own argv

    # Running `python baseline/backbone_grad.py ...` puts THIS file's directory
    # on sys.path[0], not the repo we are about to run inside -- so `import
    # models` (or EdgeCape) fails with ModuleNotFoundError before anything else
    # happens, unless the package was pip-installed. Replace sys.path[0] with
    # the target script's directory, which is exactly what `python <script>`
    # would have put there. Must happen BEFORE the detector import below.
    script_dir = os.path.dirname(os.path.abspath(script))
    sys.path[0] = script_dir
    if os.getcwd() not in sys.path:         # belt and braces: torchrun has
        sys.path.insert(1, os.getcwd())     # changed how it execs before
    print(f'[backbone_grad] import root: {script_dir}', flush=True)

    name, cls = _load_detector()
    # Refuse rather than silently no-op: a patch that stopped applying would
    # quietly turn this row back into the unpatched one, and the table would
    # hold two identical numbers under two different labels.
    if not hasattr(cls, 'extract_features'):
        raise SystemExit(f'backbone_grad: {name} has no extract_features to patch')

    (_unfreeze if mode == 'on' else _freeze)(cls, name)
    runpy.run_path(script, run_name='__main__')


if __name__ == '__main__':
    main()
