# Ablation: set-aware shot attention (keypoint_agg='attn_set').
#
# 'attn' scores each support shot from that shot's embedding alone, so it can
# learn "this feature looks reliable" but it cannot see that a shot DISAGREES
# with the other K-1. 'attn_set' additionally feeds the scorer the shot's
# deviation from the mean over the visible shots, which is the same signal the
# pseudo-label agreement filter runs on -- applied inside the model this time.
#
# Cost: shot_attn grows from Linear(C,1) to Linear(2C,1), i.e. +768 params.
# It is still zero-initialised, so training STARTS at the masked mean exactly
# as 'attn' does and the A/B against 'attn' is clean.
#
# A checkpoint trained with 'attn' will NOT load here: shot_attn.weight changes
# shape from [1, 768] to [1, 1536]. Train this variant from the same pretrained
# backbone the other variants started from, not from an attn checkpoint.
#
#   cd PoseAnything_ours && python setup.py develop
#   CUDA_VISIBLE_DEVICES=0 python train.py \
#     --config configs/cartoon/train_merged_attnset.py \
#     --work-dir work_dirs/train_attnset_100ep
_base_ = 'train_merged.py'

model = dict(keypoint_head=dict(keypoint_agg='attn_set'))

# separate wandb run name (lists are replaced, not merged, so redefine in full).
log_config = dict(interval=10, hooks=[
    dict(type='TextLoggerHook'),
    dict(type='WandbLoggerHook',
         init_kwargs=dict(project='cartoon-cape',
                          entity='quynhanhhoang572004',
                          name='attnset_100ep'),
         by_epoch=False),
])
