"""Exploratory ELCRec with assignment balance regularization."""

import math

import torch
import torch.nn.functional as F

from models.sequential.ELCRecCosine import ELCRecCosine


class ELCRecBalanced(ELCRecCosine):

    extra_log_args = ELCRecCosine.extra_log_args + [
        "balance_weight",
        "balance_temperature"
    ]

    @staticmethod
    def parse_model_args(parser):

        parser = ELCRecCosine.parse_model_args(parser)

        parser.add_argument(
            "--balance_weight",
            type=float,
            default=0.1
        )

        parser.add_argument(
            "--balance_temperature",
            type=float,
            default=0.1
        )

        return parser

    def __init__(self, args, corpus):

        super().__init__(args, corpus)

        self.balance_weight = args.balance_weight
        self.balance_temperature = args.balance_temperature

        if self.balance_weight < 0:
            raise ValueError("Invalid balance weight")

        if self.balance_temperature <= 0:
            raise ValueError("Invalid balance temperature")

        if self.balance_weight > 0 and self.icl_weight == 0:
            raise ValueError("Balance requires augmented views")

    @staticmethod
    def balance_from_logits(logits):

        probabilities = F.softmax(logits, dim=-1)

        marginal = probabilities.mean(dim=0)

        K = marginal.shape[0]

        balance_loss = (
            marginal
            * (
                marginal.clamp_min(1e-12).log()
                + math.log(K)
            )
        ).sum()

        return balance_loss

    def assignment_balance_loss(self, h1, h2):

        h = torch.cat([h1, h2], dim=0)

        centers = self.cluster.centers

        h_unit = F.normalize(h, dim=-1)
        c_unit = F.normalize(centers, dim=-1)

        logits = (
            h_unit @ c_unit.T
        ) / self.balance_temperature

        return self.balance_from_logits(logits)

    def forward(self, feed_dict):

        out = super().forward(feed_dict)

        if not self.training or self.balance_weight == 0:
            return out

        balance_loss = self.assignment_balance_loss(
            out["view1_behavior"],
            out["view2_behavior"]
        )

        out["balance_loss"] = balance_loss

        return out

    def loss(self, out_dict):

        base_loss = super().loss(out_dict)

        if self.balance_weight == 0:
            return base_loss

        return (
            base_loss
            + self.balance_weight * out_dict["balance_loss"]
        )