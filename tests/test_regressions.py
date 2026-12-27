"""Offline fixed-tensor regressions: no dataset, pretrained weights or training loop."""
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import torch
from torch import nn

from dataset.instructions import load_external_navigation_commands
from dataset.schema import NavigationCommand
from evaluation.metrics import (
    compute_batch_metrics,
    navigation_command_compliance,
    trajectory_headings,
)
from evaluation.safety import path_kinematics
from models.action_head import TrajectoryActionHead
from models.checkpoint import _validate_config_compatibility
from models.language_encoder import QwenLanguageEncoder
from models.losses import CompositeTrajectoryLoss
from training.engine import Trainer
from utils.config import ActionHeadConfig, ExperimentConfig, LanguageConfig, load_config


class RegressionTests(unittest.TestCase):
    def test_shipped_configs_validate(self):
        configs = sorted(Path("configs").glob("*.yaml"))
        self.assertTrue({"base", "trainval", "surround"} <= {path.stem for path in configs})
        for path in configs:
            with self.subTest(config=path.name):
                config = load_config(path)
                self.assertEqual(config.model.action_head.delta_parameterization, "signed")

    def test_legacy_checkpoint_requires_explicit_legacy_mode(self):
        config = ExperimentConfig()
        config.model.action_head.delta_parameterization = 'forward_only'
        saved = config.to_dict()
        saved['model']['action_head'].pop('delta_parameterization')
        model = cast(Any, nn.Linear(1, 1))
        model.experiment_config = config
        _validate_config_compatibility({'config': saved}, model)
        saved['model']['action_head']['max_step_distance'] = 1.
        with self.assertRaisesRegex(RuntimeError, 'max_step_distance'):
            _validate_config_compatibility({'config': saved}, model)

    def test_stationary_decoder_has_finite_gradients(self):
        head = TrajectoryActionHead(ActionHeadConfig(hidden_dim=8, num_heads=2,
                                    num_layers=1, num_waypoints=2, dropout=0))
        with torch.no_grad():
            cast(Any, head.delta_head[-1]).bias.zero_()
        output = head(torch.zeros(1, 2, 8), torch.zeros(1, 8))
        (output.trajectory.sum() + output.yaw.sum()).backward()
        self.assertTrue(torch.isfinite(cast(Any, head.delta_head[-1]).bias.grad).all())
        self.assertGreater(cast(Any, head.delta_head[-1]).bias.grad.abs().sum().item(), 0)

    def test_stop_requires_holding_position_through_horizon(self):
        path = torch.tensor([[[10., 0.], [0., 0.]]])
        score = navigation_command_compliance(path, torch.ones(1, 2, dtype=torch.bool), ['stop'])
        self.assertEqual(score.item(), 0.)

    def test_validation_bypasses_distributed_forward_collectives(self):
        class Policy(nn.Module):
            def forward(self, **kwargs):
                xy = torch.ones(1, 2, 2)
                return SimpleNamespace(trajectory=xy, yaw=torch.zeros(1, 2),
                                       speed=torch.ones(1, 2), log_std=None, controls=None)

        class DistributedWrapper(nn.Module):
            def __init__(self):
                super().__init__()
                self.module = Policy()

            def forward(self, **kwargs):
                raise AssertionError('Validation must not call a DDP forward collective')

        trainer = Trainer.__new__(Trainer)
        trainer.model = DistributedWrapper()
        trainer.config = ExperimentConfig()
        trainer.device = torch.device('cpu')
        trainer.dtype = torch.float32
        cast(Any, trainer).distributed = SimpleNamespace(is_main=False)
        trainer.loss_function = CompositeTrajectoryLoss(trainer.config.training.loss)
        trainer.val_loader = [{'trajectory': torch.zeros(1, 2, 2),
                              'trajectory_yaw': torch.zeros(1, 2),
                              'trajectory_speed': torch.zeros(1, 2),
                              'trajectory_mask': torch.ones(1, 2, dtype=torch.bool),
                              'command_types': ['follow_lane'],
                              **{name: torch.zeros(1) for name in
                                 ['pixel_values', 'input_ids', 'attention_mask', 'ego_pose', 'ego_state']}}]
        self.assertIn('ade', trainer.validate(0))

    def test_signed_decoder_can_stop_and_reverse(self):
        head = TrajectoryActionHead(ActionHeadConfig(hidden_dim=8, num_heads=2,
                                    num_layers=1, num_waypoints=2, dropout=0))
        with torch.no_grad():
            cast(Any, head.delta_head[-1]).bias.zero_()
            stopped = head(torch.zeros(1, 2, 8), torch.zeros(1, 8))
            self.assertTrue(torch.equal(stopped.trajectory, torch.zeros(1, 2, 2)))
            cast(Any, head.delta_head[-1]).bias.copy_(torch.tensor([-1., 1.]))
            turning = head(torch.zeros(1, 2, 8), torch.zeros(1, 8))
        self.assertTrue((turning.deltas[..., 0] < 0).all())
        self.assertTrue((turning.deltas[..., 1] > 4.2).all())
        self.assertTrue((turning.yaw > math.pi / 2).all())
        self.assertTrue((turning.deltas.norm(dim=-1) <= 12).all())

    def test_heading_preserves_negative_x(self):
        xy = torch.tensor([[[-1., 1.], [-2., 2.]]])
        expected = torch.full((1, 2), 3 * math.pi / 4)
        torch.testing.assert_close(trajectory_headings(xy), expected)
        torch.testing.assert_close(path_kinematics(xy, .5)['heading'], expected)

    def test_reject_nonboolean_leakage_attestation(self):
        command = NavigationCommand('go_straight', 'straight', 'external', 'annotations',
                                    target_independent=cast(Any, 'false'))
        self.assertTrue(command.validate())
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'commands.json'
            source.write_text(json.dumps({'target_independent': 'false',
                                          'commands': {'frame': 'straight'}}))
            with self.assertRaises(ValueError):
                load_external_navigation_commands(source)

    def test_nonfinite_prediction_fails_instead_of_disappearing(self):
        prediction = torch.tensor([[[float('nan'), 0.], [1., 0.]]])
        with self.assertRaises(ValueError):
            compute_batch_metrics(prediction, torch.zeros_like(prediction),
                                  torch.ones(1, 2, dtype=torch.bool))

    def test_old_checkpoint_does_not_silently_change_decoder(self):
        config = ExperimentConfig()
        saved = config.to_dict()
        saved['model']['action_head'].pop('delta_parameterization', None)
        model = cast(Any, nn.Linear(1, 1))
        model.experiment_config = config
        with self.assertRaisesRegex(RuntimeError, 'delta_parameterization'):
            _validate_config_compatibility({'config': saved}, model)

    def test_current_activation_checkpointing_api_is_preferred(self):
        from unittest.mock import Mock

        from utils.device import enable_activation_checkpointing

        model = Mock()
        enable_activation_checkpointing(model)
        model.activation_checkpointing_enable.assert_called_once_with(
            activation_checkpointing_kwargs={"use_reentrant": False}
        )
        model.gradient_checkpointing_enable.assert_not_called()

    def test_checkpointing_uses_nonreentrant_mode_for_frozen_inputs(self):
        class FakeLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=8, use_cache=True)
                self.model = nn.Module()
                self.model.layers = nn.ModuleList([nn.Linear(8, 8), nn.Linear(8, 8)])
                self.options = None

            def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
                self.options = gradient_checkpointing_kwargs

        fake = FakeLM()
        with patch.dict('sys.modules', {'transformers': SimpleNamespace(
                AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *a, **kw: fake))}):
            QwenLanguageEncoder(LanguageConfig(output_dim=8, unfreeze_last_n_layers=1))
        self.assertEqual(fake.options, {'use_reentrant': False})


if __name__ == '__main__':
    unittest.main()
