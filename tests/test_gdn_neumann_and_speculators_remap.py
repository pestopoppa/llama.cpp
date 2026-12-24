"""CPU-only checks for tree GDN and the opt-in DFlash2 config remap."""

from __future__ import annotations

import ast
import random
from copy import deepcopy
from pathlib import Path

import pytest
from gdn_neumann_ref import neumann, recurrent


def inputs(parents, width=8, values=6):
    rng = random.Random(4507)

    def matrix(rows, cols, scale=1.0):
        return [[rng.uniform(-scale, scale) for _ in range(cols)] for _ in range(rows)]

    n = len(parents)
    return (parents, matrix(n, width), matrix(n, width, width ** -0.5), matrix(n, values),
            [rng.uniform(-0.15, 0) for _ in parents], [rng.random() for _ in parents],
            matrix(width, values, 0.5))


def flatten(rows):
    for x in rows:
        if isinstance(x, (tuple, list)):
            yield from flatten(x)
        else:
            yield x


@pytest.mark.parametrize("parents", [
    [-1], [-1] + [0] * 47, [i - 1 for i in range(129)],
    [(i - 1) // 2 for i in range(255)],
    [-1, 0, 0, 1, 3, 2, 4, 6, 2, 7, 9, 10, 11, 5, 0, -1, 15],
    [i - 1 for i in range(64)] + [i % 64 for i in range(96)],
], ids=["root", "star", "deep", "binary", "interleaved", "deep-branches"])
def test_tree_parity(parents, request):
    args = inputs(parents)
    expected = list(flatten(recurrent(*args)))
    actual = list(flatten(neumann(*args)))
    errors = [abs(x - y) for x, y in zip(actual, expected, strict=True)]
    relative = [e / abs(y) for e, y in zip(errors, expected, strict=True) if y]
    print(f"{request.node.name} max_abs={max(errors):.6g} max_rel={max(relative):.6g}")
    assert actual == pytest.approx(expected, abs=1e-6, rel=2e-6)


@pytest.mark.parametrize("n", [7, 8, 9, 16, 17])
def test_last_required_power(n):
    # Unit keys and beta overwrite the scalar state. The first update must
    # cancel at every descendant, including the first node past a power of two.
    ones = [[1]] * n
    args = (list(range(-1, n - 1)), ones, ones, ones, [0] * n, [1] * n, [[0]])
    assert neumann(*args) == recurrent(*args) == ([[1]] + [[0]] * (n - 1), [[[1]]] * n, ones)


@pytest.mark.parametrize("evaluate", [recurrent, neumann])
def test_known_snapshots(evaluate):
    # Unit decay, a zero-beta sibling, and an off-diagonal N entry of -4.
    args = ([-1, 0, 0], [[1]] * 3, [[2]] * 3, [[3], [4], [100]], [0] * 3, [1, 1, 0], [[1]])
    assert evaluate(*args) == ([[1], [-2], [0]], [[[3]], [[-1]], [[3]]], [[3], [-1], [3]])


@pytest.mark.parametrize("evaluate", [recurrent, neumann])
def test_decay_and_scale(evaluate):
    args = ([-1, 0], [[1, 1, 1, 1]] * 2, [[1, 0, 0, 0]] * 2,
            [[2], [8]], [-0.69314718] * 2, [0, 0], [[4], [2], [0], [2]])
    assert evaluate(*args)[2] == [[2], [1]]


@pytest.mark.parametrize("parents", [[0], [-1, 2, 0], [-2]])
@pytest.mark.parametrize("evaluate", [recurrent, neumann])
def test_invalid_parent(evaluate, parents):
    with pytest.raises(ValueError, match="parent"):
        evaluate(*inputs(parents))


@pytest.fixture(scope="module")
def remap():
    # Load only the pure helper on hosts without torch, gguf or transformers.
    source = Path(__file__).resolve().parents[1] / "conversion" / "qwen.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    name = "remap_speculators_dflash2"
    assert not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name
                   for node in ast.walk(tree)), "remapping must remain opt-in"
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
    namespace = {}
    exec(compile(tree, str(source), "exec"), namespace)  # noqa: S102 - local converter source only
    return namespace[name]


@pytest.fixture
def speculators():
    return {
        "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16,
        "aux_hidden_state_layer_ids": [1, 9, 23], "block_size": 9, "mask_token_id": 151665,
        "draft_vocab_size": 151936, "tie_word_embeddings": False, "sliding_window_non_causal": True,
        "transformer_layer_config": {
            "architectures": ["Qwen3ForCausalLM"], "hidden_size": 2560, "num_hidden_layers": 5,
            "layer_types": ["sliding_attention"] * 5, "sliding_window": 2048,
        },
    }


def test_speculators_mapping(remap, speculators):
    original = deepcopy(speculators)
    mapped = remap(speculators)
    assert mapped["architectures"] == ["DFlash2DraftModel"]
    assert mapped["dflash_config"] == {
        "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16,
        "target_layer_ids": [1, 9, 23], "block_size": 9, "mask_token_id": 151665,
    }
    assert "transformer_layer_config" not in mapped
    assert mapped["hidden_size"] == 2560 and mapped["num_hidden_layers"] == 5
    assert mapped["sliding_window"] == 2048 and mapped["use_sliding_window"] is True
    assert mapped["sliding_window_non_causal"] is True
    assert mapped["layer_types"] == ["sliding_attention"] * 5
    assert mapped["vocab_size"] == 151936 and mapped["tie_word_embeddings"] is False
    assert remap(mapped) == mapped
    mapped["layer_types"].clear()
    mapped["dflash_config"]["target_layer_ids"].clear()
    assert speculators == original


@pytest.mark.parametrize("key,value", [
    ("selector_rank", 0), ("selector_rank", True), ("selector_top_k", -1),
    ("conv_kernel_size", None), ("conv_group_size", 0), ("block_size", 0),
    ("aux_hidden_state_layer_ids", [-1]), ("transformer_layer_config", []),
])
def test_invalid_speculators(remap, speculators, key, value):
    speculators[key] = value
    with pytest.raises(ValueError, match=key):
        remap(speculators)


@pytest.mark.parametrize("config", [
    {"architectures": ["Qwen3ForCausalLM"], "hidden_size": 2560, "use_sliding_window": False},
    {"architectures": ["DFlashDraftModel"], "dflash_config": {"target_layer_ids": [1], "block_size": 16}},
])
def test_default_config_unchanged(remap, config):
    original = deepcopy(config)
    assert remap(config) == original
    assert config == original
