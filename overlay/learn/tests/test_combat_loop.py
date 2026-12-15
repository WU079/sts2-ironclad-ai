"""Regression tests for the optional shared combat loop."""

import base64
import unittest
from unittest.mock import patch

import onnx
import torch

import game_ids
from combat import data, export, spec
from combat.net import CompactLoopNet, CompactUntiedNet, LoopNet, Net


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

    def test_dynamics_targets_include_enemy_hp_and_combat_over(self):
        def s(turn, hp, enemies):
            return {"obs": {"round": turn, "player": {"hp": hp, "max_hp": 100}, "enemies": enemies}}

        starts = [
            s(1, 80, [{"hp": 100, "max_hp": 100}]),
            s(2, 70, [{"hp": 60, "max_hp": 100}]),
            s(3, 65, [{"hp": 20, "max_hp": 100}]),
        ]
        win_labels = data.dynamics_targets(starts, {"died": False, "hp": 62}, horizons=4)
        self.assertEqual(win_labels[0], [(0.10, 0.0, 0.6, 0.0), (0.15, 0.0, 0.2, 0.0), (0.18, 0.0, 0.0, 1.0), (0.18, 0.0, 0.0, 1.0)])
        death_labels = data.dynamics_targets([starts[0], starts[2]], {"died": True}, horizons=3)
        self.assertEqual(death_labels[0], [(0.0, -1.0, -1.0, -1.0), (0.15, 0.0, 0.2, 0.0), (0.80, 1.0, -1.0, 1.0)])

    @torch.no_grad()
    def test_compact_loop_and_untied_params_steps_and_onnx_roundtrip(self):
        tables = game_ids.combat_tables()
        sizes = {k: len(v) for k, v in tables.items()}
        loop_net = CompactLoopNet(sizes, dim=24, hidden=48, body=128, loop_hidden=192, steps=4).eval()
        untied_net = CompactUntiedNet(sizes, dim=24, hidden=48, body=128, block_hidden=68, steps=4).eval()
        flat_net = Net(sizes, dim=24, hidden=48, body=200).eval()

        p_loop = sum(p.numel() for p in loop_net.parameters())
        p_untied = sum(p.numel() for p in untied_net.parameters())
        p_flat = sum(p.numel() for p in flat_net.parameters())
        # All three compact models are ~430k params (4x smaller than 1.85M Net) and within 3% of each other.
        self.assertLess(p_loop, 500_000)
        self.assertAlmostEqual(p_loop, p_untied, delta=15_000)
        self.assertAlmostEqual(p_loop, p_flat, delta=15_000)

        # Build a valid synthetic batch (batch=2) matching spec.INPUTS for ONNX export and weight round-trip tests.
        B = 2
        tensors = {
            "cards": torch.zeros((B, 2), dtype=torch.long),
            "ups": torch.zeros((B, 2), dtype=torch.float32),
            "piles": torch.tensor([[[1, 0, 0, 0], [0, 1, 0, 0]]] * B, dtype=torch.float32),
            "mods": torch.zeros((B, 2, 1), dtype=torch.long),
            "mod_mask": torch.zeros((B, 2, 1), dtype=torch.float32),
            "powers": torch.zeros((B, 1), dtype=torch.long),
            "power_amounts": torch.zeros((B, 1), dtype=torch.float32),
            "power_mask": torch.zeros((B, 1), dtype=torch.float32),
            "player": torch.tensor([[0.8, 0.64, 0.8, 0.0, 1.0, 1.0, 0.0, 0.1]] * B, dtype=torch.float32),
            "enemies": torch.zeros((B, 1), dtype=torch.long),
            "enemy_scalars": torch.zeros((B, 1, spec.ENEMY_SCALARS), dtype=torch.float32),
            "enemy_mask": torch.ones((B, 1), dtype=torch.float32),
            "enemy_powers": torch.zeros((B, 1, 1), dtype=torch.long),
            "enemy_power_amounts": torch.zeros((B, 1, 1), dtype=torch.float32),
            "enemy_power_mask": torch.zeros((B, 1, 1), dtype=torch.float32),
            "intents": torch.zeros((B, 1, spec.SLOTS, 1), dtype=torch.long),
            "intent_values": torch.zeros((B, 1, spec.SLOTS, 1, 2), dtype=torch.float32),
            "intent_mask": torch.ones((B, 1, spec.SLOTS, 1), dtype=torch.float32),
            "relics": torch.zeros((B, 1), dtype=torch.long),
            "relic_mask": torch.ones((B, 1), dtype=torch.float32),
            "potions": torch.zeros((B, 1), dtype=torch.long),
            "potion_mask": torch.ones((B, 1), dtype=torch.float32),
            "context": torch.zeros((B, 2), dtype=torch.long),
            "context_mask": torch.ones((B, 2), dtype=torch.float32),
            "power_stacks": torch.zeros((B, 1), dtype=torch.float32),
            "power_cards": torch.zeros((B, 1), dtype=torch.long),
            "power_card_mask": torch.zeros((B, 1), dtype=torch.float32),
            "enemy_power_stacks": torch.zeros((B, 1, 1), dtype=torch.float32),
            "enemy_power_cards": torch.zeros((B, 1, 1), dtype=torch.long),
            "enemy_power_card_mask": torch.zeros((B, 1, 1), dtype=torch.float32),
            "orbs": torch.zeros((B, 1), dtype=torch.long),
            "orb_mask": torch.zeros((B, 1), dtype=torch.float32),
            "allies": torch.zeros((B, 1), dtype=torch.long),
            "ally_scalars": torch.zeros((B, 1, 4), dtype=torch.float32),
            "ally_mask": torch.zeros((B, 1), dtype=torch.float32),
            "ally_powers": torch.zeros((B, 1, 1), dtype=torch.long),
            "ally_power_amounts": torch.zeros((B, 1, 1), dtype=torch.float32),
            "ally_power_mask": torch.zeros((B, 1, 1), dtype=torch.float32),
            "extra": torch.zeros((B, Net.N_EXTRA), dtype=torch.float32),
            "costs": torch.zeros((B, 2), dtype=torch.float32),
            "mod_amounts": torch.zeros((B, 2, 1), dtype=torch.float32),
            "relic_values": torch.zeros((B, 1, 3), dtype=torch.float32),
            "relic_status": torch.zeros((B, 1), dtype=torch.long),
            "damages": torch.zeros((B, 2), dtype=torch.float32),
            "orb_values": torch.zeros((B, 1, 2), dtype=torch.float32),
            "numbers": torch.zeros((B, 2, spec.NUMBERS), dtype=torch.float32),
            "power_details": torch.zeros((B, 1), dtype=torch.float32),
            "enemy_power_details": torch.zeros((B, 1, 1), dtype=torch.float32),
        }

        class FakeBatch:
            def inputs(self):
                return tuple(tensors[n] for n in spec.INPUTS)

        batch = FakeBatch()
        for net in (loop_net, untied_net, flat_net):
            if isinstance(net, CompactLoopNet):
                self.assertEqual(len(net.encode_steps(*batch.inputs(), steps=6)), 6)
            raw_onnx = export.onnx_bytes(net, batch)
            onnx.checker.check_model(onnx.load_from_string(raw_onnx))
            nf = {"onnx": base64.b64encode(raw_onnx).decode()}
            reloaded = export.weights(nf, net)
            for k_name, p_val in net.named_parameters():
                self.assertTrue(torch.allclose(p_val, reloaded[k_name], atol=1e-6), msg=f"mismatch on {k_name}")
