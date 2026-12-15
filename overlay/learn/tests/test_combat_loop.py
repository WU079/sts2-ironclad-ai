"""Regression tests for the optional shared combat loop."""

import unittest
from unittest.mock import patch

import torch

import game_ids
from combat import data, spec
from combat.net import LoopNet, Net


def start(turn, hp):
    return {"obs": {"round": turn, "player": {"hp": hp, "max_hp": 100}}}


class CombatLoopTests(unittest.TestCase):
    def test_hp_loss_can_be_negative_and_holds_the_winning_hp(self):
        labels = data.future_targets([start(1, 60), start(2, 54), start(3, 57)], {"died": False, "hp": 63})
        self.assertEqual(labels[0], [(0.06, 0), (0.03, 0), (-0.03, 0)])
        self.assertEqual(labels[-1], [(-0.06, 0)] * 3)

    def test_a_gap_is_masked_and_death_is_terminal(self):
        labels = data.future_targets([start(1, 45), start(3, 20)], {"died": True})
        self.assertEqual(labels[0], [(0, -1), (0.25, 0), (0.45, 1)])
        self.assertEqual(labels[-1], [(0.20, 1)] * 3)

    @torch.no_grad()
    def test_zero_start_frozen_base_and_boss_depth_in_a_mixed_batch(self):
        tables = game_ids.combat_tables()
        net = LoopNet(tables, 0.1).eval()
        for name, param in net.named_parameters():
            self.assertEqual(param.requires_grad, name.startswith("loop."))
        boss = tables["context"].index("encounter:AEONGLASS_BOSS")
        other = next(i for i, token in enumerate(tables["context"]) if not token.endswith("_BOSS"))
        inputs = [None] * len(spec.INPUTS)
        inputs[spec.INPUTS.index("context")] = torch.tensor([[other, boss], [other, other]])
        original = torch.zeros(2, Net.BODY)
        with patch.object(Net, "encode", return_value=original):
            self.assertTrue(torch.equal(net.encode(*inputs), original))
            # A unit bias adds exactly 0.5 at each step.
            net.loop[-1].bias.fill_(1.0)
            result = net.encode(*inputs)
            self.assertTrue(torch.all(result[0] == 2.0))
            self.assertTrue(torch.all(result[1] == 1.0))

    @torch.no_grad()
    def test_only_hard_encounters_receive_the_scaled_correction(self):
        tables = game_ids.combat_tables()
        net = LoopNet(tables, 0.1, hard_strength=0.25).eval()
        net.loop[-1].bias.fill_(1.0)
        encounters = ["SLIMES_WEAK", "BYRDONIS_ELITE", "AEONGLASS_BOSS"]
        ids = [tables["context"].index("encounter:" + name) for name in encounters]
        inputs = [None] * len(spec.INPUTS)
        inputs[spec.INPUTS.index("context")] = torch.tensor([[i, 0] for i in ids] + [[0, 0]])
        original = torch.ones(4, Net.BODY)
        with patch.object(Net, "encode", return_value=original):
            result = net.encode(*inputs)
        expected = torch.tensor([1.0, 1.25, 1.5, 1.0])[:, None].expand_as(original)
        self.assertTrue(torch.equal(result, expected))
