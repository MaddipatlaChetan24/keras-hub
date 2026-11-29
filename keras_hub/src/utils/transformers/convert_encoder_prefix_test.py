"""Checks that HF encoder converters accept checkpoints with or without the
task-head prefix (e.g. `roberta.`) on the weight names."""

import json
import os
import tempfile

import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.albert.albert_backbone import AlbertBackbone
from keras_hub.src.models.deit.deit_backbone import DeiTBackbone
from keras_hub.src.models.distil_bert.distil_bert_backbone import (
    DistilBertBackbone,
)
from keras_hub.src.models.roberta.roberta_backbone import RobertaBackbone
from keras_hub.src.models.vit.vit_backbone import ViTBackbone
from keras_hub.src.tests.test_case import TestCase


def _layer_norm(name, dim):
    return {f"{name}.weight": [dim], f"{name}.bias": [dim]}


def _dense(name, out_dim, in_dim):
    return {f"{name}.weight": [out_dim, in_dim], f"{name}.bias": [out_dim]}


def _roberta_shapes():
    vocab, dim, inter, positions = 16, 8, 16, 12
    shapes = {
        "embeddings.word_embeddings.weight": [vocab, dim],
        "embeddings.position_embeddings.weight": [positions, dim],
        **_layer_norm("embeddings.LayerNorm", dim),
    }
    layer = "encoder.layer.0"
    for name in ("query", "key", "value"):
        shapes.update(_dense(f"{layer}.attention.self.{name}", dim, dim))
    shapes.update(_dense(f"{layer}.attention.output.dense", dim, dim))
    shapes.update(_layer_norm(f"{layer}.attention.output.LayerNorm", dim))
    shapes.update(_dense(f"{layer}.intermediate.dense", inter, dim))
    shapes.update(_dense(f"{layer}.output.dense", dim, inter))
    shapes.update(_layer_norm(f"{layer}.output.LayerNorm", dim))
    config = {
        "vocab_size": vocab,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "hidden_size": dim,
        "intermediate_size": inter,
        "hidden_dropout_prob": 0.1,
        "max_position_embeddings": positions,
    }
    return "roberta", RobertaBackbone, shapes, config


def _distilbert_shapes():
    vocab, dim, inter, positions = 16, 8, 16, 10
    shapes = {
        "embeddings.word_embeddings.weight": [vocab, dim],
        "embeddings.position_embeddings.weight": [positions, dim],
        **_layer_norm("embeddings.LayerNorm", dim),
    }
    layer = "transformer.layer.0"
    for name in ("q_lin", "k_lin", "v_lin", "out_lin"):
        shapes.update(_dense(f"{layer}.attention.{name}", dim, dim))
    shapes.update(_layer_norm(f"{layer}.sa_layer_norm", dim))
    shapes.update(_dense(f"{layer}.ffn.lin1", inter, dim))
    shapes.update(_dense(f"{layer}.ffn.lin2", dim, inter))
    shapes.update(_layer_norm(f"{layer}.output_layer_norm", dim))
    config = {
        "vocab_size": vocab,
        "n_layers": 1,
        "n_heads": 2,
        "dim": dim,
        "hidden_dim": inter,
        "dropout": 0.1,
        "max_position_embeddings": positions,
    }
    return "distilbert", DistilBertBackbone, shapes, config


def _albert_shapes():
    vocab, emb, dim, inter, positions = 16, 4, 8, 16, 10
    shapes = {
        "embeddings.word_embeddings.weight": [vocab, emb],
        "embeddings.position_embeddings.weight": [positions, emb],
        "embeddings.token_type_embeddings.weight": [2, emb],
        **_layer_norm("embeddings.LayerNorm", emb),
        **_dense("encoder.embedding_hidden_mapping_in", dim, emb),
    }
    layer = "encoder.albert_layer_groups.0.albert_layers.0"
    shapes.update(_layer_norm(f"{layer}.full_layer_layer_norm", dim))
    for name in ("query", "key", "value", "dense"):
        shapes.update(_dense(f"{layer}.attention.{name}", dim, dim))
    shapes.update(_layer_norm(f"{layer}.attention.LayerNorm", dim))
    shapes.update(_dense(f"{layer}.ffn", inter, dim))
    shapes.update(_dense(f"{layer}.ffn_output", dim, inter))
    shapes.update(_dense("pooler", dim, dim))
    config = {
        "vocab_size": vocab,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "embedding_size": emb,
        "hidden_size": dim,
        "intermediate_size": inter,
        "num_hidden_groups": 1,
        "inner_group_num": 1,
        "attention_probs_dropout_prob": 0.0,
        "max_position_embeddings": positions,
        "type_vocab_size": 2,
    }
    return "albert", AlbertBackbone, shapes, config


def _vit_like_shapes(model_type, backbone_cls, extra_tokens):
    dim, inter, patch, image = 8, 16, 8, 16
    num_positions = (image // patch) ** 2 + 1 + extra_tokens
    shapes = {
        "embeddings.cls_token": [1, 1, dim],
        "embeddings.position_embeddings": [1, num_positions, dim],
        "embeddings.patch_embeddings.projection.weight": [dim, 3, patch, patch],
        "embeddings.patch_embeddings.projection.bias": [dim],
        **_layer_norm("layernorm", dim),
    }
    if extra_tokens:
        shapes["embeddings.distillation_token"] = [1, 1, dim]
    layer = "encoder.layer.0"
    for name in ("query", "key", "value"):
        shapes.update(_dense(f"{layer}.attention.attention.{name}", dim, dim))
    shapes.update(_dense(f"{layer}.attention.output.dense", dim, dim))
    shapes.update(_layer_norm(f"{layer}.layernorm_before", dim))
    shapes.update(_layer_norm(f"{layer}.layernorm_after", dim))
    shapes.update(_dense(f"{layer}.intermediate.dense", inter, dim))
    shapes.update(_dense(f"{layer}.output.dense", dim, inter))
    config = {
        "image_size": image,
        "patch_size": patch,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "hidden_size": dim,
        "intermediate_size": inter,
        "hidden_dropout_prob": 0.0,
        "attention_probs_dropout_prob": 0.0,
        "qkv_bias": True,
        "layer_norm_eps": 1e-12,
    }
    return model_type, backbone_cls, shapes, config


def _vit_shapes():
    return _vit_like_shapes("vit", ViTBackbone, 0)


def _deit_shapes():
    return _vit_like_shapes("deit", DeiTBackbone, 1)


class EncoderPrefixTest(TestCase):
    @pytest.mark.large
    def test_checkpoint_prefix_is_optional(self):
        safetensors_numpy = pytest.importorskip("safetensors.numpy")
        for make in (
            _roberta_shapes,
            _distilbert_shapes,
            _albert_shapes,
            _vit_shapes,
            _deit_shapes,
        ):
            model_type, backbone_cls, shapes, config = make()
            rng = np.random.default_rng(0)
            tensors = {
                key: rng.normal(scale=0.1, size=shape).astype("float32")
                for key, shape in shapes.items()
            }
            config["model_type"] = model_type
            embeddings = []
            for prefix in ("", f"{model_type}."):
                with tempfile.TemporaryDirectory() as temp_dir:
                    safetensors_numpy.save_file(
                        {prefix + k: v for k, v in tensors.items()},
                        os.path.join(temp_dir, "model.safetensors"),
                    )
                    with open(os.path.join(temp_dir, "config.json"), "w") as f:
                        json.dump(config, f)
                    backbone = backbone_cls.from_preset(temp_dir)
                embeddings.append(
                    ops.convert_to_numpy(backbone.weights[0])
                    if model_type in ("vit", "deit")
                    else ops.convert_to_numpy(
                        backbone.token_embedding.embeddings
                    )
                )
            self.assertAllEqual(embeddings[0], embeddings[1])
