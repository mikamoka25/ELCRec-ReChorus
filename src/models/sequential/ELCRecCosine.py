"""Exploratory ELCRec variant.

Only change the intent assignment metric.
Keep the original clustering loss, recommendation
loss, contrastive logits and shift fusion.
"""

import torch
import torch.nn.functional as F

from models.sequential.ELCRec import ELCRec
from models.sequential.ELCRecFull import ELCRecFull


class ELCRecCosine(ELCRecFull):

    def assign_cosine(self, h):

        centers = self.cluster.centers

        with torch.no_grad():

            h_unit = F.normalize(h, dim=-1)
            c_unit = F.normalize(centers, dim=-1)

            ids = (
                h_unit @ c_unit.T
            ).argmax(dim=1)

        return ids, centers[ids]

    def forward(self, feed_dict):

        # Original recommendation and ELCM branches
        out = ELCRec.forward(self, feed_dict)

        if not self.training or self.icl_weight == 0:
            return out

        h1 = self.encode_augmented(
            feed_dict["view1"],
            feed_dict["view1_length"]
        )

        h2 = self.encode_augmented(
            feed_dict["view2"],
            feed_dict["view2_length"]
        )

        # Only change: normalized intent assignment
        ids1, c1 = self.assign_cosine(h1)
        ids2, c2 = self.assign_cosine(h2)

        # Keep the original shift fusion
        z1 = h1 + c1
        z2 = h2 + c2

        seq_loss = self.sequence_contrastive_loss(
            z1, z2
        )

        intent_loss = self.intent_contrastive_loss(
            h1, h2, ids1, ids2
        )

        out["view1_behavior"] = h1
        out["view2_behavior"] = h2

        out["view1_intent"] = ids1
        out["view2_intent"] = ids2

        out["seq_loss"] = seq_loss
        out["intent_loss"] = intent_loss
        out["icl_loss"] = seq_loss + intent_loss

        return out