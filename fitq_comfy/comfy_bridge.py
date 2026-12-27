"""Register FITQ with ComfyUI without editing the host installation."""
from functools import wraps
import json
import logging
import math
import struct
import threading

import torch

from .cuda_rt import _rotation
from .ops import _add_residual, centered_eff_scale, clear_caches
from .spec import _spec


def install_comfy_fitq():
    from comfy import lora as comfy_lora, model_detection, ops, quant_ops, utils as comfy_utils
    from .layout import FITQLayout, _is_fitq, _sign_fingerprint

    load_original = ops._load_quantized_module
    if getattr(load_original, "_fitq_installed", False):
        return
    save_original = ops._quantized_weight_state_dict
    detect_original = model_detection.detect_unet_config
    input_act_original = ops.linear_input_act
    resolve_vbar_original = getattr(ops, "resolve_cast_module_with_vbar", None)
    copy_to_param_original = getattr(comfy_utils, "copy_to_param", None)
    lora_keys_unet_original = getattr(comfy_lora, "model_lora_keys_unet", None)
    lora_keys_clip_original = getattr(comfy_lora, "model_lora_keys_clip", None)
    state_dict_tls = threading.local()

    if copy_to_param_original is not None:
        @wraps(copy_to_param_original)
        def _fitq_copy_to_param(obj, attr, value):
            attrs = attr.split(".")
            target_obj = obj
            for name in attrs[:-1]:
                target_obj = getattr(target_obj, name)
            prev = getattr(target_obj, attrs[-1])
            prev_is_fitq = _is_fitq(prev)
            val_is_fitq = _is_fitq(value)
            if not (prev_is_fitq or val_is_fitq):
                return copy_to_param_original(obj, attr, value)
            if (
                prev_is_fitq
                and val_is_fitq
                and prev._qdata.shape == value._qdata.shape
                and prev._qdata.dtype == value._qdata.dtype
                and prev._qdata.device == value._qdata.device
                and type(prev.params) is type(value.params)
            ):
                prev._qdata.copy_(value._qdata)
                prev.params.copy_from(value.params)
                return
            # Representation (dense <-> packed FITQ) or device/shape differs: replace parameter cleanly.
            comfy_utils.set_attr_param(obj, attr, value)

        comfy_utils.copy_to_param = _fitq_copy_to_param

    def _fitq_set_weight(module, weight, inplace_update=False, seed=None, return_weight=False, **kwargs):
        cur = getattr(module, "weight", None)
        if isinstance(weight, quant_ops.QuantizedTensor):
            if return_weight:
                return weight
            if (
                inplace_update
                and isinstance(cur, quant_ops.QuantizedTensor)
                and cur._qdata.shape == weight._qdata.shape
                and cur._qdata.dtype == weight._qdata.dtype
                and cur._qdata.device == weight._qdata.device
                and type(cur.params) is type(weight.params)
            ):
                cur._qdata.copy_(weight._qdata)
                if hasattr(cur.params, "copy_from"):
                    cur.params.copy_from(weight.params)
                return
            module.weight = torch.nn.Parameter(weight, requires_grad=False)
            return
        target_dtype = getattr(cur, "dtype", weight.dtype)
        weight = weight.to(target_dtype)
        if return_weight:
            return weight
        if (
            inplace_update
            and isinstance(cur, torch.Tensor)
            and not isinstance(cur, quant_ops.QuantizedTensor)
            and cur.shape == weight.shape
            and cur.dtype == weight.dtype
        ):
            cur.data.copy_(weight.to(device=cur.device))
            return
        module.weight = torch.nn.Parameter(weight, requires_grad=False)

    @wraps(load_original)
    def load(module, super_load, state_dict, prefix, local_metadata, strict,
             missing_keys, unexpected_keys, error_msgs, load_extra_params=False):
        meta_key = prefix + "comfy_quant"
        metadata = state_dict.get(meta_key)
        if metadata is not None:
            conf = json.loads(metadata.cpu().numpy().tobytes())
            fmt = conf.get("format")
            if fmt in ("fitq", "fitq2") and prefix + "weight" in state_dict:
                device = module.factory_kwargs["device"]
                n, k = module._orig_shape
                code = _spec(conf["code"])
                ver_raw = conf.get("version")
                if fmt == "fitq2" or (ver_raw is not None and str(ver_raw).startswith("2")):
                    if code.version < 2:
                        raise ValueError(
                            f"{prefix}FITQ 2.0 layer refuses FITQ 1.0 code {code.name!r}"
                        )
                unit = float(conf["unit"])
                rot_in, rot_out = int(conf["rot_in"]), int(conf["rot_out"])
                _rotation(rot_in, k, 4096)
                _rotation(rot_out, n, 128)
                if not math.isfinite(unit) or unit <= 0:
                    raise ValueError(f"{prefix}FITQ unit must be finite and positive")
                try:
                    unit_f32 = struct.unpack("=f", struct.pack("=f", unit))[0]
                except OverflowError as exc:
                    raise ValueError(f"{prefix}FITQ unit overflows FP32") from exc
                if not math.isfinite(unit_f32) or unit_f32 <= 0:
                    raise ValueError(f"{prefix}FITQ unit must remain finite and positive in FP32")
                tile_order = conf.get("tile_order", "row_major")
                if tile_order not in ("row_major", "input_major"):
                    raise ValueError(f"{prefix}unsupported FITQ tile_order {tile_order!r}")
                a8_block_size = conf.get("a8_block_size")
                if a8_block_size is not None:
                    a8_block_size = int(a8_block_size)
                    if a8_block_size < 16 or a8_block_size % 16 != 0 or k % a8_block_size != 0:
                        raise ValueError(
                            f"{prefix}a8_block_size={a8_block_size} must be a multiple of 16 dividing K={k}"
                        )

                def pop(name, dtype, shape, required=True):
                    key = prefix + name
                    value = state_dict.pop(key, None)
                    if value is None and not required:
                        return None
                    if value is None or value.dtype != dtype or value.shape != shape:
                        raise ValueError(f"{key} must be {dtype} with shape {shape}")
                    return value.to(device=device).contiguous()

                if n % 16 or k % 16:
                    raise ValueError(f"{prefix}FITQ dimensions must be multiples of 16")
                if k > 65536:
                    raise ValueError(f"{prefix}FITQ K={k} exceeds maximum supported width 65536")

                w_key = prefix + "weight"
                raw_w = state_dict.pop(w_key, None)
                if raw_w is None or raw_w.dtype not in (torch.int32, torch.uint32):
                    raise ValueError(f"{w_key} must be int32/uint32 packed FITQ streams")
                if raw_w.dtype == torch.uint32:
                    raw_w = raw_w.view(torch.int32)
                nt, kt = n // 16, k // 16
                if tile_order == "row_major":
                    if raw_w.shape == (nt, kt * code.W):
                        weight = raw_w.to(device=device).contiguous()
                    elif raw_w.shape == (nt, kt, code.W):
                        weight = raw_w.reshape(nt, kt * code.W).to(device=device).contiguous()
                    else:
                        raise ValueError(f"{w_key} must have shape {(nt, kt * code.W)} or {(nt, kt, code.W)}")
                else:
                    if raw_w.shape == (kt, nt, code.W):
                        weight = raw_w.permute(1, 0, 2).contiguous().reshape(nt, kt * code.W).to(device=device).contiguous()
                    elif raw_w.shape == (kt, nt * code.W):
                        weight = raw_w.reshape(kt, nt, code.W).permute(1, 0, 2).contiguous().reshape(nt, kt * code.W).to(device=device).contiguous()
                    else:
                        raise ValueError(f"{w_key} (input_major) must have shape {(kt, nt, code.W)} or {(kt, nt * code.W)}")

                scale_dtype = torch.float32 if code.version >= 2 else torch.float16
                scale = pop("weight_scale", scale_dtype, (n,))
                if not bool(torch.isfinite(scale).all()):
                    raise ValueError(f"{prefix}weight_scale contains non-finite values")
                if code.version >= 2:
                    tiny = torch.finfo(torch.float32).tiny
                    if not bool(((scale == 0) | (scale.abs() >= tiny)).all()):
                        raise ValueError(f"{prefix}FITQ 2.0 weight_scale contains subnormal values")
                sign_in = pop("weight_sign_in", torch.int32, ((k + 31) // 32,), rot_in > 1)
                sign_out = pop("weight_sign_out", torch.int32, ((n + 31) // 32,), rot_out > 1)
                for s_name, s_tensor, s_width in (("weight_sign_in", sign_in, k), ("weight_sign_out", sign_out, n)):
                    if s_tensor is not None and (s_width % 32):
                        last_word = int(s_tensor[-1].item()) & 0xFFFFFFFF
                        pad_mask = (0xFFFFFFFF << (s_width % 32)) & 0xFFFFFFFF
                        if last_word & pad_mask:
                            raise ValueError(f"{prefix}{s_name} has nonzero padding bits")
                state_dict.pop(meta_key)
                eff_scale = scale.float().mul_(unit)
                eff_ver = None if eff_scale.is_inference() else eff_scale._version
                scale_ver = None if scale.is_inference() else scale._version
                sign_ver = None if (sign_in is None or sign_in.is_inference()) else sign_in._version
                params = FITQLayout.Params(scale, module.factory_kwargs["dtype"], (n, k),
                                           code.name, unit, rot_in, rot_out, sign_in, sign_out,
                                           eff_scale, False, _sign_fingerprint(sign_in),
                                           centered_eff_scale(code.name, eff_scale), eff_ver,
                                           scale_ver, sign_ver, a8_block_size)
                module.quant_format = fmt
                module.layout_type = "FITQLayout"
                module._full_precision_mm_config = conf.get("full_precision_matrix_mult", False)
                module._full_precision_mm = (
                    module._full_precision_mm or module._full_precision_mm_config
                    or fmt in module._disabled_formats or "fitq" in module._disabled_formats
                )
                module.weight = torch.nn.Parameter(
                    quant_ops.QuantizedTensor(weight, "FITQLayout", params), requires_grad=False)
                if hasattr(module, "set_weight"):
                    module.set_weight = _fitq_set_weight.__get__(module, type(module))
                manually_loaded = [prefix + "weight"]
                if load_extra_params:
                    extra_names = quant_ops.QUANT_ALGOS.get(fmt, {}).get("parameters", set())
                    for param_name in extra_names:
                        if param_name in {"weight_scale", "weight_scale_2"}:
                            continue
                        param_key = prefix + param_name
                        val = state_dict.pop(param_key, None)
                        if val is None:
                            continue
                        module.register_parameter(
                            param_name,
                            torch.nn.Parameter(val.to(device=device), requires_grad=False),
                        )
                        manually_loaded.append(param_key)
                super_load(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
                for key in manually_loaded:
                    if key in missing_keys:
                        missing_keys.remove(key)
                return
        return load_original(module, super_load, state_dict, prefix, local_metadata, strict,
                             missing_keys, unexpected_keys, error_msgs, load_extra_params)

    @wraps(save_original)
    def save(module, sd, prefix, extra_quant_conf=None, extra_quant_params=()):
        weight = getattr(module, "weight", None)
        qfmt = getattr(module, "quant_format", None)
        if qfmt not in ("fitq", "fitq2") or not isinstance(
            weight, quant_ops.QuantizedTensor
        ):
            return save_original(module, sd, prefix, extra_quant_conf, extra_quant_params)
        # FITQ state tensors already include the full "weight" names.
        sd.update(weight.state_dict(prefix))
        if getattr(state_dict_tls, "logical_weight_shapes", False):
            # ComfyUI's lora key-mapping computes fused slice offsets (e.g. MOSS proj.qkv,
            # QwenImage gate_up, Flux3 qkv, MiniMaxH3 PDD heads) from sd[k].shape[0].
            # FITQ packs 16x16 tiles so qdata.shape[0] == N // 16; expose logical (N, K).
            sd[prefix + "weight"] = torch.empty(
                tuple(weight.shape), device="meta", dtype=weight.params.orig_dtype
            )
        bias = getattr(module, "bias", None)
        if bias is not None:
            sd[prefix + "bias"] = bias
        p = weight.params
        spec = _spec(p.code)
        conf = dict(extra_quant_conf or {}, format=qfmt, code=p.code, unit=p.unit,
                    rot_in=p.rot_in, rot_out=p.rot_out)
        if spec.version >= 2:
            conf["version"] = "2.0"
        if p.a8_block_size is not None:
            conf["a8_block_size"] = int(p.a8_block_size)
        if module._full_precision_mm_config:
            conf["full_precision_matrix_mult"] = True
        sd[prefix + "comfy_quant"] = torch.tensor(list(json.dumps(conf).encode()), dtype=torch.uint8)
        for name in extra_quant_params:
            value = getattr(module, name, None)
            if value is not None:
                sd[prefix + name] = value
        return sd

    @wraps(detect_original)
    def detect(state_dict, key_prefix, metadata=None):
        # MOSS reads the FFN width and Krea2 reads Q/K projection widths
        # before MixedPrecisionOps has constructed the logical weights.
        logical = None
        for key in state_dict:
            if not key.startswith(key_prefix) or not key.endswith(".comfy_quant"):
                continue
            weight_key = key.removesuffix("comfy_quant") + "weight"
            packed = state_dict.get(weight_key)
            if packed is None or packed.dtype not in (torch.int32, torch.uint32) or packed.ndim not in (2, 3):
                continue
            conf = json.loads(state_dict[key].cpu().numpy().tobytes())
            if conf.get("format") in ("fitq", "fitq2"):
                w_words = _spec(conf["code"]).W
                tile_order = conf.get("tile_order", "row_major")
                if tile_order == "input_major":
                    if packed.ndim == 3:
                        n_rows, k_cols = packed.shape[1] * 16, packed.shape[0] * 16
                    else:
                        n_rows, k_cols = (packed.shape[1] // w_words) * 16, packed.shape[0] * 16
                else:
                    if packed.ndim == 3:
                        n_rows, k_cols = packed.shape[0] * 16, packed.shape[1] * 16
                    else:
                        n_rows, k_cols = packed.shape[0] * 16, (packed.shape[1] // w_words) * 16
                if logical is None:
                    logical = dict(state_dict)
                logical[weight_key] = torch.empty(
                    (n_rows, k_cols), device="meta", dtype=torch.bfloat16,
                )
        return detect_original(state_dict if logical is None else logical, key_prefix, metadata)

    @wraps(input_act_original)
    def input_act(linear, x, input_act, act_weight=None, act_eps=0.0,
                  residual=None, residual_scale=None):
        if getattr(linear, "quant_format", None) in ("fitq", "fitq2") and not getattr(linear, "comfy_force_forward", False):
            has_hooks = bool(
                getattr(linear, "_forward_hooks", None)
                or getattr(linear, "_forward_pre_hooks", None)
                or torch.nn.modules.module._global_forward_hooks
                or torch.nn.modules.module._global_forward_pre_hooks
            )
            if (
                has_hooks
                or getattr(linear, "pre_quant_scale", None) is not None
                or getattr(linear, "weight_lowvram_function", None) is not None
                or getattr(linear, "bias_lowvram_function", None) is not None
                or getattr(linear, "weight_function", None)
                or getattr(linear, "bias_function", None)
            ):
                # The fused helper bypasses Module.__call__ (hooks/pre_quant_scale), and
                # LoRA-patched FITQ weights run as dense float so running CastBiasWeightContext
                # here would dequantize + apply lowvram_fn twice before falling back to linear().
                x = ops._eager_input_act(x, input_act, act_weight, act_eps)
                return _add_residual(linear(x), residual, residual_scale)
        return input_act_original(linear, x, input_act, act_weight, act_eps, residual, residual_scale)

    if resolve_vbar_original is not None:
        @wraps(resolve_vbar_original)
        def resolve_vbar(s, *args, **kwargs):
            prefetch = getattr(s, "_prefetch", None)
            if (
                getattr(s, "quant_format", None) in ("fitq", "fitq2")
                and getattr(s, "weight_lowvram_function", None) is not None
                and isinstance(prefetch, dict)
                and not prefetch.get("resident", False)
            ):
                return_weights = bool(args[5]) if len(args) >= 6 else bool(kwargs.get("return_weights", True))
                if not return_weights:
                    # Prefetch path (model_prefetch.pin_modules): do not RTN-requantize into the
                    # VBAR slot or wastefully compute & discard dequant+LoRA. Set _v_relayout=True
                    # so pin_modules skips relayout/GEMV cleanly, and defer patching to forward().
                    s._v_signature = None
                    s._v_relayout = True
                    return None
                new_args = list(args)
                new_kwargs = dict(kwargs)
                if len(new_args) >= 5:
                    new_args[4] = False
                else:
                    new_kwargs["want_requant"] = False
                saved_sig = prefetch.get("signature")
                prefetch["signature"] = None
                try:
                    return resolve_vbar_original(s, *new_args, **new_kwargs)
                finally:
                    prefetch["signature"] = saved_sig
            return resolve_vbar_original(s, *args, **kwargs)

        ops.resolve_cast_module_with_vbar = resolve_vbar

    if lora_keys_unet_original is not None:
        @wraps(lora_keys_unet_original)
        def _fitq_model_lora_keys_unet(*args, **kwargs):
            prev = getattr(state_dict_tls, "logical_weight_shapes", False)
            state_dict_tls.logical_weight_shapes = True
            try:
                return lora_keys_unet_original(*args, **kwargs)
            finally:
                state_dict_tls.logical_weight_shapes = prev

        comfy_lora.model_lora_keys_unet = _fitq_model_lora_keys_unet

    if lora_keys_clip_original is not None:
        @wraps(lora_keys_clip_original)
        def _fitq_model_lora_keys_clip(*args, **kwargs):
            prev = getattr(state_dict_tls, "logical_weight_shapes", False)
            state_dict_tls.logical_weight_shapes = True
            try:
                return lora_keys_clip_original(*args, **kwargs)
            finally:
                state_dict_tls.logical_weight_shapes = prev

        comfy_lora.model_lora_keys_clip = _fitq_model_lora_keys_clip

    try:
        from comfy import model_patcher
        patcher_classes = [model_patcher.ModelPatcher]
        dyn_cls = getattr(model_patcher, "ModelPatcherDynamic", None)
        if dyn_cls is not None and dyn_cls not in patcher_classes:
            patcher_classes.append(dyn_cls)
        for cls in patcher_classes:
            for method_name in ("unpatch_model", "partially_unload", "patch_model"):
                if method_name not in cls.__dict__:
                    continue
                orig_method = cls.__dict__[method_name]
                if callable(orig_method) and not getattr(orig_method, "_fitq_cache_wrapped", False):
                    @wraps(orig_method)
                    def _wrapped_mp(self, *args, _orig=orig_method, **kwargs):
                        clear_caches()
                        try:
                            return _orig(self, *args, **kwargs)
                        finally:
                            clear_caches()
                    _wrapped_mp._fitq_cache_wrapped = True
                    setattr(cls, method_name, _wrapped_mp)
    except Exception as exc:
        logging.getLogger(__name__).warning("FITQ failed to install ModelPatcher cache hooks: %s", exc)

    quant_ops.register_layout_class("FITQLayout", FITQLayout)
    algo_desc = {
        "storage_t": torch.int32, "parameters": {"weight_scale", "input_scale", "pre_quant_scale"},
        "comfy_tensor_layout": "FITQLayout", "quantize_input": False,
    }
    quant_ops.QUANT_ALGOS["fitq"] = dict(algo_desc)
    quant_ops.QUANT_ALGOS["fitq2"] = dict(algo_desc)
    load._fitq_installed = True
    ops._load_quantized_module = load
    ops._quantized_weight_state_dict = save
    model_detection.detect_unet_config = detect
    ops.linear_input_act = input_act
