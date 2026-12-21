
"""ELCRec in ReChorus: Stage 1, ELCM integration.

ICL is not implemented in this development version.
"""

import torch

from models.sequential.SASRec import SASRec
from utils.elcrec_cluster import IntentCluster


class ELCRec(SASRec):

    reader = 'SeqReader'
    runner = 'BaseRunner'

    extra_log_args = SASRec.extra_log_args + [
        'n_clusters',
        'cluster_alpha',
        'intent_pooling'
    ]

    @staticmethod
    def parse_model_args(parser):
        parser = SASRec.parse_model_args(parser)

        parser.add_argument(
            '--n_clusters', type=int, default=256
        )
        parser.add_argument(
            '--cluster_alpha', type=float, default=1.0
        )

        parser.add_argument(
            '--intent_pooling',
            type=str,
            default='concat',
            choices=['concat', 'mean']
        )

        return parser

    def __init__(self, args, corpus):
        super().__init__(args, corpus)

        self.n_clusters = args.n_clusters
        self.cluster_alpha = args.cluster_alpha

        if self.history_max <= 0:
            raise ValueError("history_max must be positive")

        if self.cluster_alpha < 0:
            raise ValueError("cluster_alpha must be non-negative")

        # Equation (2): concatenate pooling dimension
        self.intent_pooling = getattr(
            args, 'intent_pooling', 'concat'
        )

        if self.intent_pooling == 'mean':
            self.intent_dim = self.emb_size
        else:
            self.intent_dim = self.history_max * self.emb_size

        # Register learnable clustering centers
        self.cluster = IntentCluster(
            hidden_size=self.intent_dim,
            n_clusters=self.n_clusters
        )

    def encode_history(self, history, lengths):
        """Reuse the original SASRec encoding procedure."""

        seq_len = history.shape[1]

        valid_his = (history > 0).long()

        position = (
            lengths[:, None]
            - self.len_range[None, :seq_len]
        ) * valid_his

        hidden = (
            self.i_embeddings(history)
            + self.p_embeddings(position)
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

        hidden = hidden * valid_his[:, :, None].float()

        return hidden

    def pool_behavior(self, hidden, lengths):
        """Equation (2): fixed-length concatenate pooling.

        Right-align valid encoded items, with zero padding
        on the left, following the paper's sequence layout.
        """

        if self.intent_pooling == 'mean':
            return (
                hidden.sum(dim=1)
                / lengths[:, None].clamp(min=1).float()
            )

        batch_size, seq_len, dim = hidden.shape
        T = self.history_max

        positions = torch.arange(
            T, device=hidden.device
        )[None, :]

        source = positions - (T - lengths[:, None])

        valid = source >= 0

        indices = source.clamp(
            min=0, max=seq_len - 1
        )

        aligned = hidden.gather(
            1,
            indices.unsqueeze(-1).expand(-1, -1, dim)
        )

        aligned = aligned * valid.unsqueeze(-1)

        return aligned.reshape(batch_size, T * dim)

    def forward(self, feed_dict):
        self.check_list = []

        history = feed_dict['history_items']
        lengths = feed_dict['lengths']
        item_ids = feed_dict['item_id']

        # Shared Transformer encoder
        hidden = self.encode_history(history, lengths)

        # Original SASRec recommendation branch
        batch_index = torch.arange(
            history.shape[0], device=history.device
        )

        last_hidden = hidden[batch_index, lengths - 1]

        item_vectors = self.i_embeddings(item_ids)

        prediction = (
            last_hidden[:, None, :] * item_vectors
        ).sum(-1)

        out_dict = {'prediction': prediction}

        # ELCM branch: training only
        if self.training:
            behavior = self.pool_behavior(hidden, lengths)

            out_dict['behavior'] = behavior
            out_dict['cluster_loss'] = self.cluster(behavior)

        return out_dict

    def loss(self, out_dict):
        # Keep the original ReChorus BPR loss
        rec_loss = super().loss(out_dict)

        cluster_loss = out_dict['cluster_loss']

        return rec_loss + self.cluster_alpha * cluster_loss
