# The full method: set-aware shot attention + SupCon. This is the cell that
# should top the ablation table if the set-aware scorer earns its place --
# compare it against train_merged_supcon.py, which is the same thing with the
# plain 'attn' scorer.
#
# Inherits the SupCon settings from train_merged_supcon.py and only switches
# the aggregator, so the two differ by exactly one line.
#
#   cd PoseAnything_ours && python setup.py develop
#   CUDA_VISIBLE_DEVICES=0 python train.py \
#     --config configs/cartoon/train_merged_attnset_supcon.py \
#     --work-dir work_dirs/train_attnset_supcon_100ep
_base_ = 'train_merged_supcon.py'

model = dict(keypoint_head=dict(keypoint_agg='attn_set'))

# separate wandb run name (lists are replaced, not merged, so redefine in full).
log_config = dict(interval=10, hooks=[
    dict(type='TextLoggerHook'),
    dict(type='WandbLoggerHook',
         init_kwargs=dict(project='cartoon-cape',
                          entity='quynhanhhoang572004',
                          name='attnset_supcon_100ep'),
         by_epoch=False),
])
