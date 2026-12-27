"""Architecture signatures and quantization policies for DiT checkpoints."""
import re

from ..spec import CODE_SPECS

PRESETS = ("quality", "balanced", "compact", "ultra", "extreme")
_BLOCKS = {
    "anima": {"blocks"},
    "moss": {"layers"},
    "krea2": {"blocks"},
    "minimax_h3": {"blocks", "layers", "transformer_blocks"},
    "minimax_h3_image": {"blocks", "layers", "transformer_blocks"},
    "generic": {
        "blocks", "layers", "transformer_blocks", "single_transformer_blocks",
        "double_blocks", "single_blocks", "joint_blocks",
    },
}
_KEEP = {
    "x_embedder", "video_embedder", "first", "final_layer", "final_linear_video", "last",
    "time_embedding", "time_embedder", "t_embedder", "tmlp", "tproj", "adaln_modulation",
    "adaln_proj", "shared_block_modulation", "video_head_modulation", "llm_adapter",
    "token_refiner", "video_patch_proj", "audio_patch_proj", "condition_proj",
    "text_embedder", "txtfusion", "txtmlp", "modulation", "token_emb", "pos_emb",
    "audio_embedder", "audio_head", "video_head", "patch_embed", "proj_out",
}
_MLP = re.compile(r"(^|[._])(mlp|ff|ffn|feed_forward|feedforward)([._]|$)")


def detect_architecture(keys):
    keys = tuple(keys)
    if any(key.endswith("txtfusion.projector.weight") for key in keys):
        return "krea2"
    if any(key.endswith("shared_block_modulation.weight") for key in keys) and any(
        key.endswith("layers.0.proj.ffn_up_gate.weight") for key in keys
    ):
        return "moss"
    if any(key.endswith("llm_adapter.blocks.0.cross_attn.q_proj.weight") for key in keys):
        return "anima"
    if any(key.endswith("video_patch_proj.weight") for key in keys) and any(
        key.endswith("condition_proj.weight") for key in keys
    ):
        if any(key.endswith("audio_patch_proj.weight") for key in keys):
            return "minimax_h3"
        return "minimax_h3_image"
    if any(key.endswith("blocks.0.attn.qkv_proj.weight") for key in keys) and any(
        key.endswith("blocks.0.mlp.fc1.weight") for key in keys
    ):
        return "minimax_h3"
    return "generic"


def count_blocks(keys, architecture):
    """Return the number of main transformer blocks (max index + 1), or 0."""
    block_names = _BLOCKS.get(architecture, _BLOCKS["generic"])
    max_idx = -1
    for key in keys:
        parts = key.lower().split(".")
        if any(part in _KEEP for part in parts[:-1]):
            continue
        for idx, part in enumerate(parts):
            if part in block_names and idx + 1 < len(parts) and parts[idx + 1].isdigit():
                b = int(parts[idx + 1])
                if b > max_idx:
                    max_idx = b
                break
    return max_idx + 1


def select_code(key, shape, architecture, *, preset="balanced", code=None,
                num_blocks=None, protect_anima_edges=True, fitq_version=1):
    """Choose a code for aligned transformer linears; return None for BF16."""
    if code is not None and code not in CODE_SPECS:
        raise ValueError(f"Unknown FITQ code {code!r}")
    if preset not in PRESETS:
        raise ValueError(f"Unknown FITQ preset {preset!r}")
    if fitq_version not in (1, 2):
        raise ValueError(f"Unknown fitq_version {fitq_version!r}; expected 1 or 2")
    if not key.endswith(".weight") or len(shape) != 2:
        return None
    n, k = shape
    if n <= 0 or k <= 0 or n % 16 or k % 32 or k > 65536:
        return None
    parts = key.lower().split(".")
    if any(part in _KEEP or part.startswith(("adaln", "norm")) or part.endswith("norm")
           or "embed" in part for part in parts[:-1]):
        return None
    block_idx = None
    for idx, part in enumerate(parts):
        if part in _BLOCKS[architecture] and idx + 1 < len(parts) and parts[idx + 1].isdigit():
            block_idx = int(parts[idx + 1])
            break
    if block_idx is None:
        return None
    is_mlp = bool(_MLP.search(key.lower()))
    # Match Anima INT8-ConvRot edge protection: keep first/last block and early MLPs (1..3) exact BF16.
    if architecture == "anima" and protect_anima_edges and num_blocks is not None and num_blocks >= 8:
        if block_idx == 0 or block_idx == num_blocks - 1 or (is_mlp and 1 <= block_idx <= 3):
            return None
    if code is not None:
        return code
    if fitq_version == 2:
        attention, mlp = {
            "quality": ("fq6", "fq5"),
            "balanced": ("fq4" if architecture == "krea2" else "fq5", "fq4"),
            "compact": ("fq4", "fq3p5"),
            "ultra": ("fq3", "fq2p5"),
            "extreme": ("fq2p5", "fq2"),
        }[preset]
    else:
        attention, mlp = {
            "quality": ("t6", "t5"),
            "balanced": ("t4" if architecture == "krea2" else "t5", "t4"),
            "compact": ("t4", "t3p5"),
            "ultra": ("t3p5", "t2p5"),
            "extreme": ("t3p5", "t2"),
        }[preset]
    return mlp if is_mlp else attention
