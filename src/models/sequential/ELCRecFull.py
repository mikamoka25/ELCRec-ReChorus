
"""Full ELCRec adaptation for ReChorus.

Includes ELCM and intent-assisted contrastive learning.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.sequential.ELCRec import ELCRec


class ELCRecFull(ELCRec):

    extra_log_args = ELCRec.extra_log_args + [
        'icl_weight', 'icl_temperature',
        'crop_ratio', 'mask_ratio', 'reorder_ratio'
    ]

    @staticmethod
    def parse_model_args(parser):
        parser = ELCRec.parse_model_args(parser)

        parser.add_argument(
            '--icl_weight', type=float, default=0.1
        )
        parser.add_argument(
            '--icl_temperature', type=float, default=1.0
        )
        parser.add_argument(
            '--crop_ratio', type=float, default=0.2
        )
        parser.add_argument(
            '--mask_ratio', type=float, default=0.7
        )
        parser.add_argument(
            '--reorder_ratio', type=float, default=0.2
        )

        return parser

    def __init__(self, args, corpus):
        super().__init__(args, corpus)

        self.icl_weight = args.icl_weight
        self.temperature = args.icl_temperature

        self.crop_ratio = args.crop_ratio
        self.mask_ratio = args.mask_ratio
        self.reorder_ratio = args.reorder_ratio

        if self.temperature <= 0:
            raise ValueError("Temperature must be positive")

        if self.icl_weight < 0:
            raise ValueError("ICL weight must be non-negative")

        for ratio in (
            self.crop_ratio,
            self.mask_ratio,
            self.reorder_ratio
        ):
            if not 0 <= ratio <= 1:
                raise ValueError("Invalid augmentation ratio")

        # Separate mask token, outside the item candidate space
        self.mask_token = self.item_num

        self.mask_embedding = nn.Parameter(
            torch.empty(self.emb_size)
        )

        nn.init.normal_(
            self.mask_embedding,
            mean=0.0,
            std=0.01
        )

    def encode_augmented(self, history, lengths):
        """Encode augmented views with the shared Transformer."""

        seq_len = history.shape[1]

        positions = torch.arange(
            seq_len, device=history.device
        )[None, :]

        valid = positions < lengths[:, None]

        is_mask = history == self.mask_token

        # Replace out-of-range mask IDs before item lookup
        safe_history = history.masked_fill(is_mask, 0)

        item_vectors = self.i_embeddings(safe_history)

        item_vectors = torch.where(
            is_mask.unsqueeze(-1),
            self.mask_embedding.view(1, 1, -1),
            item_vectors
        )

        position_ids = (
            lengths[:, None] - positions
        ) * valid.long()

        hidden = (
            item_vectors
            + self.p_embeddings(position_ids)
        )

        attn_mask = torch.tril(
            torch.ones(
                (1, 1, seq_len, seq_len),
                dtype=torch.long,
                device=history.device
            )
        )

        for block in self.transformer_block:
            hidden = block(hidden, attn_mask)

        hidden = hidden * valid.unsqueeze(-1)

        return self.pool_behavior(hidden, lengths)

    def sequence_contrastive_loss(self, z1, z2):
        """Equation (4): symmetric sequence InfoNCE."""

        B = z1.shape[0]

        z = torch.cat([z1, z2], dim=0)

        # Dot-product similarity
        logits = (z @ z.T) / self.temperature

        # Exclude an anchor from its own comparison set
        self_mask = torch.eye(
            2 * B,
            dtype=torch.bool,
            device=z.device
        )

        logits = logits.masked_fill(
            self_mask, float('-inf')
        )

        # View 1 <-> View 2 positive pair mapping
        targets = (
            torch.arange(2 * B, device=z.device) + B
        ) % (2 * B)

        # Mean over users, sum of two directions
        return 2.0 * F.cross_entropy(logits, targets)

    def intent_contrastive_loss(self, h1, h2, ids1, ids2):
        """Equation (6): behavior-intent InfoNCE."""

        h = torch.cat([h1, h2], dim=0)

        targets = torch.cat([ids1, ids2], dim=0)

        logits = (
            h @ self.cluster.centers.T
        ) / self.temperature

        return 2.0 * F.cross_entropy(logits, targets)

    def forward(self, feed_dict):
        # Reuse recommendation and ELCM branches
        out = super().forward(feed_dict)

        if not self.training or self.icl_weight == 0:
            return out

        # Encode two augmented views
        h1 = self.encode_augmented(
            feed_dict['view1'],
            feed_dict['view1_length']
        )

        h2 = self.encode_augmented(
            feed_dict['view2'],
            feed_dict['view2_length']
        )

        # Equation (5): nearest intent assignment
        ids1, c1 = self.cluster.assign(h1)
        ids2, c2 = self.cluster.assign(h2)

        # Shift fusion
        z1 = h1 + c1
        z2 = h2 + c2

        seq_loss = self.sequence_contrastive_loss(
            z1, z2
        )

        intent_loss = self.intent_contrastive_loss(
            h1, h2, ids1, ids2
        )

        out['view1_behavior'] = h1
        out['view2_behavior'] = h2
        out['view1_intent'] = ids1
        out['view2_intent'] = ids2

        out['seq_loss'] = seq_loss
        out['intent_loss'] = intent_loss

        # Equation (7)
        out['icl_loss'] = seq_loss + intent_loss

        return out

    def loss(self, out_dict):
        base_loss = super().loss(out_dict)

        if self.icl_weight == 0:
            return base_loss

        # Equation (8)
        return (
            base_loss
            + self.icl_weight * out_dict['icl_loss']
        )

    class Dataset(ELCRec.Dataset):

        def augment(self, sequence):
            seq = np.array(
                sequence, dtype=np.int64
            ).copy()

            n = len(seq)

            # Randomly choose Crop, Mask or Reorder
            op = np.random.randint(0, 3)

            if op == 0:
                # Crop: retain one contiguous subsequence
                k = max(
                    1,
                    int(n * self.model.crop_ratio)
                )

                start = np.random.randint(
                    0, n - k + 1
                )

                seq = seq[start:start + k].copy()

            elif op == 1:
                # Mask: replace selected valid items
                k = int(n * self.model.mask_ratio)

                if k > 0:
                    indices = np.random.choice(
                        n, size=k, replace=False
                    )

                    seq[indices] = self.model.mask_token

            else:
                # Reorder: shuffle a contiguous subsequence
                k = int(n * self.model.reorder_ratio)

                if k > 1:
                    start = np.random.randint(
                        0, n - k + 1
                    )

                    segment = seq[start:start + k].copy()
                    np.random.shuffle(segment)

                    seq[start:start + k] = segment

            return seq

        def _get_feed_dict(self, index):
            feed = super()._get_feed_dict(index)

            if (
                self.phase == 'train'
                and self.model.icl_weight > 0
            ):
                sequence = feed['history_items']

                view1 = self.augment(sequence)
                view2 = self.augment(sequence)

                feed['view1'] = view1
                feed['view2'] = view2

                feed['view1_length'] = len(view1)
                feed['view2_length'] = len(view2)

            return feed
