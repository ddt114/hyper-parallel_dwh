# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""End-to-end CPU coverage of the V4.1 text recipe's Indexer backward switch."""

import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import yaml
from torch.utils.checkpoint import DefaultDeviceType

from hyper_parallel.components.losses.model_output import ModelOutputLoss
from hyper_parallel.components.modules.attention.compressed_sparse_attention2 import compressed_sparse_attention2 as csa2
from hyper_parallel.core.activation_memory.api import checkpoint_wrapper
from hyper_parallel.models.deepseek_v41.adapter.policies.activation_checkpointing import (
    configure_deepseek_v41_activation_checkpointing,
)
from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41ForCausalLM
from hyper_parallel.models.replacement import apply_module_replacements, compile_module_replacements
from hyper_parallel.trainer.base import BaseTrainer
from hyper_parallel.trainer.config import entries_to_module_replacements
from hyper_parallel.trainer.config.parser import load_training_config
from tests.common.deepseek_v41_pipeline import make_config


class TestIndexerBackwardRecipe(unittest.TestCase):
    """Exercise YAML resolution, replacement, and the real shared-key training loss."""

    def test_shared_key_backward_switch(self) -> None:
        """Full and Reindex share one backward and preserve loss and parameter gradients."""
        previous_device = DefaultDeviceType.get_device_type()
        self.addCleanup(DefaultDeviceType.set_device_type, previous_device)
        DefaultDeviceType.set_device_type("cpu")
        recipe = (Path(__file__).resolve().parents[4] / "examples/training_demo/deepseek_v41"
                  / "train_deepseek_v41_online.yaml")
        document = yaml.safe_load(recipe.read_text(encoding="utf-8"))
        attention = next(entry for entry in document["plan_overrides"] if entry["match"] == "model.layers.*.self_attn")
        # Keep CPU execution on the reference attention backend.
        document = {key: document[key] for key in ("model", "optimizer", "fsdp_config")}
        document["plan_overrides"] = [attention]
        impl = attention["replace"]["implementation"]
        impl.update(use_fused_ops=False, preserve_indexer_kl_inputs=True)

        with tempfile.TemporaryDirectory() as directory:
            config = make_config(directory)
            config.num_hidden_layers = 2
            config.v41_engram_layer_ids = []
            config.layer_types = ["compressed_sparse_attention"] * 2
            config.mlp_layer_types = ["moe"] * 2
            config.v41_compress_ratios = [1, 1]
            config.v41_kv_source_layer_ids = [0]
            config.v41_index_source_layer_ids = [0, 1]
            config.v41_candidate_source_layer_id = -1
            config.index_topk = 4
            config.v41_indexer_loss_coeff = document["model"]["indexer_loss_coeff"]
            tokens = torch.tensor([[1, 4, 2, 6, 7, 3, 5, 2]])
            results = []
            for enabled in (False, True):
                impl["dsa_layerwise_indexer_backward"] = enabled
                path = Path(directory) / "train.yaml"
                path.write_text(yaml.safe_dump(document), encoding="utf-8")
                settings = load_training_config(path)
                torch.manual_seed(73)
                model = DeepseekV41ForCausalLM(config)
                replacements = entries_to_module_replacements(settings.plan_overrides)
                apply_module_replacements(model, compile_module_replacements(model, replacements))
                layers = list(model.model.layers)
                executions = []
                for layer_id, layer in enumerate(layers):
                    layer.register_forward_pre_hook(lambda module, _inputs: executions.append(module))
                    model.model.layers[layer_id] = checkpoint_wrapper(layer)
                configure_deepseek_v41_activation_checkpointing(model)
                indexers = [layer.self_attn.indexer for layer in model.model.layers]
                self.assertEqual([layer.self_attn.dsa_layerwise_indexer_backward for layer in model.model.layers],
                                 [enabled, enabled])
                with patch.object(csa2, "backward_aux_losses", wraps=csa2.backward_aux_losses) as backward:
                    def check_forward(_module, _inputs, _output):
                        self.assertEqual(backward.call_count, int(enabled))
                        if enabled:
                            self.assertEqual(len(backward.call_args.args[0]), 2)
                        for indexer in indexers:
                            self.assertEqual(indexer.q_b_proj.weight.grad is not None, enabled)
                        self.assertIsNone(model.model.embed_tokens.weight.grad)

                    model.register_forward_hook(check_forward)
                    trainer = BaseTrainer.__new__(BaseTrainer)
                    trainer.device = torch.device("cpu")
                    trainer.model = model
                    trainer.model_fwd_context = nullcontext()
                    trainer.model_bwd_context = nullcontext()
                    trainer.graph_compiler = None
                    trainer.model_integration = Mock()
                    trainer.config = settings
                    trainer.mesh = SimpleNamespace(sequence_parallel=False, tp_size=1, dp_cp_mesh=None,
                                                   dp_size=1, cp_size=1)
                    trainer.loss_fn = ModelOutputLoss()
                    trainer.begin_loss_step()
                    trainer.current_token_counts = {"foundation_tokens": torch.tensor(tokens.numel() - 1)}
                    loss, _ = trainer.forward_backward_step({"input_ids": tokens, "labels": tokens})
                    self.assertEqual(backward.call_count, int(enabled))
                    for layer in layers:
                        self.assertEqual(executions.count(layer), 2)
                gradients = {name: param.grad.detach().clone() for name, param in model.named_parameters()
                             if param.grad is not None}
                for indexer in indexers:
                    self.assertGreater(indexer.q_b_proj.weight.grad.abs().sum().item(), 0)
                results.append((loss.detach(), gradients))
        torch.testing.assert_close(*results)
