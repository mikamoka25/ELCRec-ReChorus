import math

import torch
import torch.nn.functional as F

from models.sequential.ELCRecBalanced import ELCRecBalanced


class ELCRecInfo(ELCRecBalanced):
    """
    Exploratory ELCRec variant with information
    maximization regularization.

    L_IM = log(K) - H(C) + H(C|X)
         = log(K) - I(X; C)
    """

    @staticmethod
    def balance_from_logits(logits):

        log_prob = F.log_softmax(logits, dim=-1)
        prob = log_prob.exp()

        marginal = prob.mean(dim=0)

        marginal_entropy = -(
            marginal * marginal.clamp_min(1e-12).log()
        ).sum()

        conditional_entropy = -(
            prob * log_prob
        ).sum(dim=-1).mean()

        return (
            math.log(logits.shape[-1])
            - marginal_entropy
            + conditional_entropy
        )