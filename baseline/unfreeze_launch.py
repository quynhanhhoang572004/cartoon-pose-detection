"""Run an EdgeCape entry point with its DINOv2 backbone unfrozen.

WHY THIS ROW HAS TO EXIST
EdgeCape freezes its backbone by design: `extract_features` wraps the DINOv2
calls in `torch.no_grad()` (EdgeCape/models/detectors/EdgeCape.py:187), so
fine-tuning it on cartoons adapts the head and leaves the features exactly as
MP-100 left them. Our model fine-tunes Swin-V2 end to end. Reporting those two
side by side without saying so invites the obvious objection -- that the
baseline was hobbled -- and the objection would be fair.

So this launcher produces the generous row: EdgeCape, same data, same schedule,
but allowed to adapt its features too. Whatever the gap is after that is a gap
the method actually owns.

WHY A LAUNCHER AND NOT AN EDIT
Editing their source would mean the published numbers and ours came from
different code, and nobody could tell which lines differed. Here the patch is
one function in one file, applied at runtime and printed when it happens, and
`baseline/EdgeCape` stays byte-identical to the authors' commit. The default
run does not import this file at all.

    python baseline/unfreeze_launch.py train.py --config ... --work-dir ...
"""
import runpy
import sys


def _unfrozen_extract_features(self, img_s, img_q):
    # Identical to EdgeCape.extract_features minus the `with torch.no_grad():`
    # -- same layer, same n, same reshape, so the forward value is unchanged.
    # Only the graph differs, which is the whole point.
    feature_q = self.encoder_query.get_intermediate_layers(img_q, n=1, reshape=True)[0]
    feature_s = [self.encoder_sample.get_intermediate_layers(img, n=1, reshape=True)[0]
                 for img in img_s]
    return feature_q, feature_s


def main():
    if len(sys.argv) < 2:
        raise SystemExit('usage: unfreeze_launch.py <script.py> [args...]')
    script = sys.argv[1]
    sys.argv = sys.argv[1:]          # the script sees its own argv

    from EdgeCape.models.detectors.EdgeCape import EdgeCape

    # Refuse rather than silently no-op if upstream restructures this: a patch
    # that stops applying would quietly turn this row back into the frozen one.
    if not hasattr(EdgeCape, 'extract_features'):
        raise SystemExit('unfreeze_launch: EdgeCape has no extract_features to patch')
    EdgeCape.extract_features = _unfrozen_extract_features
    print('[unfreeze] EdgeCape.extract_features patched -- DINOv2 now receives '
          'gradients and is in the optimizer', flush=True)

    runpy.run_path(script, run_name='__main__')


if __name__ == '__main__':
    main()
