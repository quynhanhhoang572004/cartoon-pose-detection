from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import (Conv2d, Linear, xavier_init)
from mmcv.cnn.bricks.transformer import build_positional_encoding
from mmpose.core.evaluation import keypoint_pck_accuracy
from mmpose.core.post_processing import transform_preds
from mmpose.models import HEADS
from mmpose.models.utils.ops import resize

from models.models.utils import build_transformer


def inverse_sigmoid(x, eps=1e-3):
    x = x.clamp(min=0, max=1)
    x1 = x.clamp(min=eps)
    x2 = (1 - x).clamp(min=eps)
    return torch.log(x1 / x2)


class TokenDecodeMLP(nn.Module):
    '''
    The MLP used to predict coordinates from the support keypoints tokens.
    '''

    def __init__(self,
                 in_channels,
                 hidden_channels,
                 out_channels=2,
                 num_layers=3):
        super(TokenDecodeMLP, self).__init__()
        layers = []
        for i in range(num_layers):
            if i == 0:
                layers.append(nn.Linear(in_channels, hidden_channels))
                layers.append(nn.GELU())
            else:
                layers.append(nn.Linear(hidden_channels, hidden_channels))
                layers.append(nn.GELU())
        layers.append(nn.Linear(hidden_channels, out_channels))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)


@HEADS.register_module()
class PoseHead(nn.Module):
    '''
    In two stage regression A3, the proposal generator are moved into transformer.
    All valid proposals will be added with an positional embedding to better regress the location
    '''

    def __init__(self,
                 in_channels,
                 transformer=None,
                 positional_encoding=dict(
                     type='SinePositionalEncoding',
                     num_feats=128,
                     normalize=True),
                 encoder_positional_encoding=dict(
                     type='SinePositionalEncoding',
                     num_feats=512,
                     normalize=True),
                 share_kpt_branch=False,
                 num_decoder_layer=3,
                 with_heatmap_loss=False,
                 with_bb_loss=False,
                 bb_temperature=0.2,
                 heatmap_loss_weight=2.0,
                 support_order_dropout=-1,
                 keypoint_agg='mean',
                 with_contrast_loss=False,
                 contrast_loss_weight=0.1,
                 contrast_temp=0.1,
                 extra=None,
                 train_cfg=None,
                 test_cfg=None):
        super().__init__()

        self.in_channels = in_channels
        # ============================================================== #
        #  OUR CONTRIBUTION (1/4): variance-aware support aggregation      #
        #  Motivation: stock PoseAnything fuses the K support shots with a #
        #  plain unweighted mean (see forward()). Under cartoon squash &   #
        #  stretch the same keypoint varies wildly across shots, so the    #
        #  mean washes out and is dragged by occluded/garbage shots. We    #
        #  make the shot-aggregation selectable and add robust variants.   #
        #    'mean'     : original PoseAnything behaviour (baseline).       #
        #    'weighted' : param-free, weight each shot by its support-      #
        #                 heatmap energy (a visibility/confidence proxy).   #
        #    'attn'     : learnable attention over shots, invisible-keypoint#
        #                 shots masked out before the softmax (our method). #
        #    'attn_set' : 'attn', but the scorer also sees how far the shot #
        #                 DEVIATES from the other shots -- see below.       #
        #                                                                   #
        #  Why 'attn_set' exists. 'attn' scores each shot from its own       #
        #  embedding alone, so it can learn "this feature looks reliable"    #
        #  but it CANNOT see that a shot disagrees with the other K-1. Yet   #
        #  disagreement across shots is exactly the confidence signal the    #
        #  pseudo-label filter in generate_pseudo.py runs on. 'attn_set'     #
        #  feeds the scorer [emb, emb - masked_mean(emb)], so the same       #
        #  principle -- support-set redundancy is a confidence signal -- is  #
        #  applied INSIDE the model as well as outside it. Cost: one extra   #
        #  in_channels-wide row in a single Linear.                          #
        # ============================================================== #
        assert keypoint_agg in ('mean', 'weighted', 'attn', 'attn_set')
        self.keypoint_agg = keypoint_agg
        # ============================================================== #
        #  OUR CONTRIBUTION (3): keypoint-identity contrastive embedding   #
        #  (SupCon). All characters share the SAME 21-keypoint layout, so  #
        #  the keypoint INDEX (0..20) is a cross-character label. SupCon   #
        #  pulls "keypoint j of character A" toward "keypoint j of         #
        #  character B" and pushes different keypoint types apart, making  #
        #  the support embeddings character-invariant -> better transfer   #
        #  to UNSEEN cartoon characters. Off by default (baseline intact); #
        #  the loss is computed inside get_loss() from a cache set in      #
        #  forward(), so pam.py needs no changes.                          #
        # ============================================================== #
        self.with_contrast_loss = with_contrast_loss
        self.contrast_loss_weight = contrast_loss_weight
        self.contrast_temp = contrast_temp
        self._contrast_cache = None
        self.positional_encoding = build_positional_encoding(positional_encoding)
        self.encoder_positional_encoding = build_positional_encoding(encoder_positional_encoding)
        self.transformer = build_transformer(transformer)
        self.embed_dims = self.transformer.d_model
        self.with_heatmap_loss = with_heatmap_loss
        self.with_bb_loss = with_bb_loss
        self.bb_temperature = bb_temperature
        self.heatmap_loss_weight = heatmap_loss_weight
        self.support_order_dropout = support_order_dropout

        assert 'num_feats' in positional_encoding
        num_feats = positional_encoding['num_feats']
        assert num_feats * 2 == self.embed_dims, 'embed_dims should' \
                                                 f' be exactly 2 times of num_feats. Found {self.embed_dims}' \
                                                 f' and {num_feats}.'
        if extra is not None and not isinstance(extra, dict):
            raise TypeError('extra should be dict or None.')
        """Initialize layers of the transformer head."""
        self.input_proj = Conv2d(self.in_channels, self.embed_dims, kernel_size=1)
        self.query_proj = Linear(self.in_channels, self.embed_dims)
        # --- OUR CONTRIBUTION (2/4): learnable per-shot scorer (agg='attn') ---
        # Scores each shot's per-keypoint embedding; a softmax over shots turns
        # these scores into the aggregation weights. ~in_channels params only,
        # so it stays safe in the 20-image few-shot regime.
        # 'attn_set' feeds [emb, emb - masked_mean] and so needs twice the
        # input width. Everything else about the layer is unchanged, which
        # keeps the two variants directly comparable.
        if self.keypoint_agg in ('attn', 'attn_set'):
            scorer_in = self.in_channels * (2 if self.keypoint_agg == 'attn_set' else 1)
            self.shot_attn = Linear(scorer_in, 1)
        # Instantiate the proposal generator and subsequent keypoint branch.
        kpt_branch = TokenDecodeMLP(
            in_channels=self.embed_dims, hidden_channels=self.embed_dims)
        if share_kpt_branch:
            self.kpt_branch = nn.ModuleList(
                [kpt_branch for i in range(num_decoder_layer)])
        else:
            self.kpt_branch = nn.ModuleList(
                [deepcopy(kpt_branch) for i in range(num_decoder_layer)])

        self.train_cfg = {} if train_cfg is None else train_cfg
        self.test_cfg = {} if test_cfg is None else test_cfg
        self.target_type = self.test_cfg.get('target_type', 'GaussianHeatMap')

    def init_weights(self):
        for m in self.modules():
            if hasattr(m, 'weight') and m.weight.dim() > 1:
                xavier_init(m, distribution='uniform')
        """Initialize weights of the transformer head."""
        # The initialization for transformer is important
        self.transformer.init_weights()
        # initialization for input_proj & prediction head
        for mlp in self.kpt_branch:
            nn.init.constant_(mlp.mlp[-1].weight.data, 0)
            nn.init.constant_(mlp.mlp[-1].bias.data, 0)
        nn.init.xavier_uniform_(self.input_proj.weight, gain=1)
        nn.init.constant_(self.input_proj.bias, 0)

        nn.init.xavier_uniform_(self.query_proj.weight, gain=1)
        nn.init.constant_(self.query_proj.bias, 0)

        # OUR CONTRIBUTION: zero-init the shot scorer so that at start every
        # shot scores 0 -> softmax is uniform -> aggregation == masked mean.
        # The new arch therefore BEGINS identical to the pretrained baseline
        # (minus occluded shots) and only learns to deviate during training.
        # This stabilizes fine-tuning and makes the old-vs-new A/B clean.
        if self.keypoint_agg in ('attn', 'attn_set'):
            nn.init.constant_(self.shot_attn.weight, 0)
            nn.init.constant_(self.shot_attn.bias, 0)

    # ==================================================================== #
    #  OUR CONTRIBUTION (3/4): the shot-aggregation operator                 #
    #  Replaces PoseAnything's `torch.mean(torch.stack(...), 0)`. This is    #
    #  the paper's core novelty: the fused token is what the Graph           #
    #  Transformer uses as its keypoint query, so a sharper, outlier-robust  #
    #  aggregation directly improves localization in the many-shot /         #
    #  high-variance cartoon setting.                                        #
    # ==================================================================== #
    def _aggregate_shots(self, query_embed_list, shot_energy_list):
        """Aggregate per-keypoint support embeddings over the K shots.

        Args:
            query_embed_list: list of K tensors, each [bs, num_kpt, C].
            shot_energy_list: list of K tensors, each [bs, num_kpt]; per-shot
                support-heatmap energy used as a visibility/confidence proxy.
        Returns:
            Tensor [bs, num_kpt, C] — the aggregated support keypoint tokens.
        """
        emb = torch.stack(query_embed_list, dim=0)          # [K, bs, num_kpt, C]

        # K==1: nothing to aggregate; every method collapses to the single shot.
        if emb.shape[0] == 1 or self.keypoint_agg == 'mean':
            return emb.mean(0)

        energy = torch.stack(shot_energy_list, dim=0)       # [K, bs, num_kpt]

        if self.keypoint_agg == 'weighted':
            # param-free: weight each shot by its (normalized) heatmap energy.
            w = energy / (energy.sum(0, keepdim=True) + 1e-8)
            return (emb * w.unsqueeze(-1)).sum(0)

        # 'attn' / 'attn_set': learnable score per shot, invisible shots masked.
        vis = energy >= 1e-6                                # [K, bs, num_kpt]

        if self.keypoint_agg == 'attn_set':
            # What the scorer is shown: the shot itself AND how far it sits
            # from the other shots. Without the second half the scorer sees
            # one shot at a time and cannot recognise an outlier at all.
            #
            # The reference is the mean over VISIBLE shots only. Using the
            # plain mean would let a shot whose keypoint is occluded (and
            # whose embedding is therefore meaningless) drag the reference,
            # which would make every other shot look like the outlier.
            w = vis.unsqueeze(-1).to(emb.dtype)             # [K, bs, num_kpt, 1]
            mu = (emb * w).sum(0, keepdim=True) / w.sum(0, keepdim=True).clamp(min=1.0)
            score = self.shot_attn(torch.cat([emb, emb - mu], dim=-1)).squeeze(-1)
        else:
            score = self.shot_attn(emb).squeeze(-1)         # [K, bs, num_kpt]

        score = score.masked_fill(~vis, float('-inf'))
        attn = torch.softmax(score, dim=0)
        # guard: a keypoint invisible in *every* shot yields all -inf -> nan.
        attn = torch.nan_to_num(attn, nan=0.0)
        return (emb * attn.unsqueeze(-1)).sum(0)

    def forward(self, x, feature_s, target_s, mask_s, skeleton):
        """"Forward function for a single feature level.

        Args:
            x (Tensor): Input feature from backbone's single stage, shape
                [bs, c, h, w].

        Returns:
            all_cls_scores (Tensor): Outputs from the classification head,
                shape [nb_dec, bs, num_query, cls_out_channels]. Note
                cls_out_channels should includes background.
            all_bbox_preds (Tensor): Sigmoid outputs from the regression
                head with normalized coordinate format (cx, cy, w, h).
                Shape [nb_dec, bs, num_query, 4].
        """
        # construct binary masks which used for the transformer.
        # NOTE following the official DETR repo, non-zero values representing
        # ignored positions, while zero values means valid positions.

        # process query image feature
        x = self.input_proj(x)
        bs, dim, h, w = x.shape

        # Disable the support keypoint positional embedding
        support_order_embedding = x.new_zeros((bs, self.embed_dims, 1, target_s[0].shape[1])).to(torch.bool)

        # Feature map pos embedding
        masks = x.new_zeros((x.shape[0], x.shape[2], x.shape[3])).to(torch.bool)
        pos_embed = self.positional_encoding(masks)

        # process keypoint token feature
        query_embed_list = []
        shot_energy_list = []
        for i, (feature, target) in enumerate(zip(feature_s, target_s)):
            # resize the support feature back to the heatmap sizes.
            resized_feature = resize(
                input=feature,
                size=target.shape[-2:],
                mode='bilinear',
                align_corners=False)
            # per-keypoint support-heatmap energy BEFORE normalization; a proxy
            # for whether this keypoint is visible/annotated in this shot.
            shot_energy_list.append(target.flatten(2).sum(-1))  # [bs, num_kpt]
            target = target / (target.sum(dim=-1).sum(dim=-1)[:, :, None, None] + 1e-8)
            support_keypoints = target.flatten(2) @ resized_feature.flatten(2).permute(0, 2, 1)
            query_embed_list.append(support_keypoints)

        # --- OUR CONTRIBUTION (4/4): aggregate shots via _aggregate_shots ---
        # Original PoseAnything here was simply:
        #     support_keypoints = torch.mean(torch.stack(query_embed_list, 0), 0)
        # We route it through our selectable, variance-aware aggregator instead.
        support_keypoints = self._aggregate_shots(query_embed_list, shot_energy_list)
        # OUR CONTRIBUTION (3): stash the aggregated per-keypoint support
        # embedding [bs, num_kpt, C] + its validity mask for the SupCon loss.
        # Cached (not returned) so pam.py's forward/predict signatures are
        # untouched; get_loss() reads and clears it in the same forward pass.
        if self.with_contrast_loss and self.training:
            self._contrast_cache = (support_keypoints, mask_s)
        support_keypoints = support_keypoints * mask_s
        support_keypoints = self.query_proj(support_keypoints)
        masks_query = (~mask_s.to(torch.bool)).squeeze(-1)  # True indicating this query matched no actual joints.

        # outs_dec: [nb_dec, bs, num_query, c]
        # memory: [bs, c, h, w]
        # x = Query image feature, support_keypoints = Support keypoint feature
        outs_dec, initial_proposals, out_points, similarity_map = self.transformer(x,
                                                                                   masks,
                                                                                   support_keypoints,
                                                                                   pos_embed,
                                                                                   support_order_embedding,
                                                                                   masks_query,
                                                                                   self.positional_encoding,
                                                                                   self.kpt_branch,
                                                                                   skeleton)

        output_kpts = []
        for idx in range(outs_dec.shape[0]):
            layer_delta_unsig = self.kpt_branch[idx](outs_dec[idx])
            layer_outputs_unsig = layer_delta_unsig + inverse_sigmoid(
                out_points[idx])
            output_kpts.append(layer_outputs_unsig.sigmoid())

        return torch.stack(output_kpts, dim=0), initial_proposals, similarity_map

    def supcon_loss(self, emb, mask, temp=0.1):
        """Supervised contrastive loss (Khosla 2020) over support keypoint
        embeddings, using the keypoint INDEX as the class label.

        Args:
            emb  : [bs, num_kpt, C] aggregated per-keypoint support embeddings.
            mask : [bs, num_kpt, 1] 1 = keypoint present/visible, 0 = pad/occ.
            temp : softmax temperature (smaller = harder positives).
        Returns:
            scalar loss. Same keypoint type across characters -> pulled close;
            different keypoint types -> pushed apart.
        """
        bs, nk, C = emb.shape
        # label of every slot = its keypoint index (shared layout across chars)
        labels = torch.arange(nk, device=emb.device)[None].expand(bs, nk)
        valid = mask.squeeze(-1) > 0                      # [bs, num_kpt]
        feats = emb[valid]                                # [N, C] drop pad/occ
        labels = labels[valid]                            # [N]
        if feats.shape[0] < 2:                            # no pair to contrast
            return emb.sum() * 0.0                        # keeps graph, =0
        feats = F.normalize(feats, dim=-1)                # cosine space
        sim = feats @ feats.t() / temp                    # [N, N] similarities
        eye = torch.eye(feats.shape[0], dtype=torch.bool, device=emb.device)
        # positives = same keypoint index, excluding self
        pos = (labels[:, None] == labels[None, :]) & ~eye
        sim = sim.masked_fill(eye, -1e9)                  # never compare to self
        logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)   # log-softmax
        pos_cnt = pos.sum(1)
        # mean log-likelihood of the positives for each anchor
        loss = -(logp * pos).sum(1) / pos_cnt.clamp(min=1)
        has_pos = pos_cnt > 0                             # skip lonely keypoints
        return loss[has_pos].mean() if has_pos.any() else emb.sum() * 0.0

    def get_loss(self, output, initial_proposals, similarity_map, target, target_heatmap, target_weight, target_sizes):
        # Calculate top-down keypoint loss.
        losses = dict()
        # denormalize the predicted coordinates.
        num_dec_layer, bs, nq = output.shape[:3]
        target_sizes = target_sizes.to(output.device)  # [bs, 1, 2]
        target = target / target_sizes
        target = target[None, :, :, :].repeat(num_dec_layer, 1, 1, 1)

        # set the weight for unset query point to be zero
        normalizer = target_weight.squeeze(dim=-1).sum(dim=-1)  # [bs, ]
        normalizer[normalizer == 0] = 1

        # compute the heatmap loss
        if self.with_heatmap_loss:
            losses['heatmap_loss'] = self.heatmap_loss(
                similarity_map, target_heatmap, target_weight,
                normalizer) * self.heatmap_loss_weight

        # compute l1 loss for inital_proposals
        proposal_l1_loss = F.l1_loss(
            initial_proposals, target[0], reduction="none")
        proposal_l1_loss = proposal_l1_loss.sum(
            dim=-1, keepdim=False) * target_weight.squeeze(dim=-1)
        proposal_l1_loss = proposal_l1_loss.sum(
            dim=-1, keepdim=False) / normalizer  # [bs, ]
        losses['proposal_loss'] = proposal_l1_loss.sum() / bs

        # compute l1 loss for each layer
        for idx in range(num_dec_layer):
            layer_output, layer_target = output[idx], target[idx]
            l1_loss = F.l1_loss(
                layer_output, layer_target, reduction="none")  # [bs, query, 2]
            l1_loss = l1_loss.sum(
                dim=-1, keepdim=False) * target_weight.squeeze(
                dim=-1)  # [bs, query]
            # normalize the loss for each sample with the number of visible joints
            l1_loss = l1_loss.sum(dim=-1, keepdim=False) / normalizer  # [bs, ]
            losses['l1_loss' + '_layer' + str(idx)] = l1_loss.sum() / bs

        # OUR CONTRIBUTION (3): keypoint-identity SupCon on the support
        # embeddings cached in forward(). Weighted small so it regularizes the
        # embedding space without overriding the localization losses above.
        if self.with_contrast_loss and self._contrast_cache is not None:
            emb, cmask = self._contrast_cache
            losses['contrast_loss'] = self.supcon_loss(
                emb, cmask, self.contrast_temp) * self.contrast_loss_weight
            self._contrast_cache = None   # clear so it can't leak across steps

        return losses

    def get_max_coords(self, heatmap, heatmap_size=64):
        B, C, H, W = heatmap.shape
        heatmap = heatmap.view(B, C, -1)
        max_cor = heatmap.argmax(dim=2)
        row, col = torch.floor(max_cor / heatmap_size), max_cor % heatmap_size
        support_joints = torch.cat((row.unsqueeze(-1), col.unsqueeze(-1)), dim=-1)
        return support_joints

    def heatmap_loss(self, similarity_map, target_heatmap, target_weight,
                     normalizer):
        # similarity_map: [bs, num_query, h, w]
        # target_heatmap: [bs, num_query, sh, sw]
        # target_weight: [bs, num_query, 1]

        # preprocess the similarity_map
        h, w = similarity_map.shape[-2:]
        # similarity_map = torch.clamp(similarity_map, 0.0, None)
        similarity_map = similarity_map.sigmoid()

        target_heatmap = F.interpolate(
            target_heatmap, size=(h, w), mode='bilinear')
        target_heatmap = (target_heatmap /
                          (target_heatmap.max(dim=-1)[0].max(dim=-1)[0] + 1e-10)[:, :, None,
                          None])  # make sure sum of each query is 1

        l2_loss = F.mse_loss(
            similarity_map, target_heatmap, reduction="none")  # bs, nq, h, w
        l2_loss = l2_loss * target_weight[:, :, :, None]  # bs, nq, h, w
        l2_loss = l2_loss.flatten(2, 3).sum(-1) / (h * w)  # bs, nq
        l2_loss = l2_loss.sum(-1) / normalizer  # bs,

        return l2_loss.mean()

    def get_accuracy(self, output, target, target_weight, target_sizes, height=256):
        """Calculate accuracy for top-down keypoint loss.

        Args:
            output (torch.Tensor[NxKx2]): estimated keypoints in ABSOLUTE coordinates.
            target (torch.Tensor[NxKx2]): gt keypoints in ABSOLUTE coordinates.
            target_weight (torch.Tensor[NxKx1]): Weights across different joint types.
            target_sizes (torch.Tensor[Nx2): shapes of the image.
        """
        # NOTE: In POMNet, PCK is estimated on 1/8 resolution, which is slightly different here.

        accuracy = dict()
        output = output * float(height)
        output, target, target_weight, target_sizes = (
            output.detach().cpu().numpy(), target.detach().cpu().numpy(),
            target_weight.squeeze(-1).long().detach().cpu().numpy(),
            target_sizes.squeeze(1).detach().cpu().numpy())

        _, avg_acc, _ = keypoint_pck_accuracy(
            output,
            target,
            target_weight.astype(np.bool8),
            thr=0.2,
            normalize=target_sizes)
        accuracy['acc_pose'] = float(avg_acc)

        return accuracy

    def decode(self, img_metas, output, img_size, **kwargs):
        """Decode the predicted keypoints from prediction.

        Args:
            img_metas (list(dict)): Information about data augmentation
                By default this includes:
                - "image_file: path to the image file
                - "center": center of the bbox
                - "scale": scale of the bbox
                - "rotation": rotation of the bbox
                - "bbox_score": score of bbox
            output (np.ndarray[N, K, H, W]): model predicted heatmaps.
        """
        batch_size = len(img_metas)
        W, H = img_size
        output = output * np.array([W, H])[None, None, :]  # [bs, query, 2], coordinates with recovered shapes.

        if 'bbox_id' or 'query_bbox_id' in img_metas[0]:
            bbox_ids = []
        else:
            bbox_ids = None

        c = np.zeros((batch_size, 2), dtype=np.float32)
        s = np.zeros((batch_size, 2), dtype=np.float32)
        image_paths = []
        score = np.ones(batch_size)
        for i in range(batch_size):
            c[i, :] = img_metas[i]['query_center']
            s[i, :] = img_metas[i]['query_scale']
            image_paths.append(img_metas[i]['query_image_file'])

            if 'query_bbox_score' in img_metas[i]:
                score[i] = np.array(
                    img_metas[i]['query_bbox_score']).reshape(-1)
            if 'bbox_id' in img_metas[i]:
                bbox_ids.append(img_metas[i]['bbox_id'])
            elif 'query_bbox_id' in img_metas[i]:
                bbox_ids.append(img_metas[i]['query_bbox_id'])

        preds = np.zeros(output.shape)
        for idx in range(output.shape[0]):
            # BUGFIX: was indexing with stale `i` (= batch_size-1) instead of
            # `idx`, so with test batch_size>1 every query but the last got
            # preds=(0,0) (keypoints dumped at the corner). Harmless at bs==1
            # (test.py sets samples_per_gpu=1) but breaks batched inference/demo.
            preds[idx] = transform_preds(
                output[idx],
                c[idx],
                s[idx], [W, H],
                use_udp=self.test_cfg.get('use_udp', False))

        all_preds = np.zeros((batch_size, preds.shape[1], 3), dtype=np.float32)
        all_boxes = np.zeros((batch_size, 6), dtype=np.float32)
        all_preds[:, :, 0:2] = preds[:, :, 0:2]
        all_preds[:, :, 2:3] = 1.0
        all_boxes[:, 0:2] = c[:, 0:2]
        all_boxes[:, 2:4] = s[:, 0:2]
        all_boxes[:, 4] = np.prod(s * 200.0, axis=1)
        all_boxes[:, 5] = score

        result = {}

        result['preds'] = all_preds
        result['boxes'] = all_boxes
        result['image_paths'] = image_paths
        result['bbox_ids'] = bbox_ids

        return result
