"""Comfy Kitchen's FITQ weight layout and ATen dispatch."""
import hashlib

from dataclasses import dataclass, fields, replace

import torch
from comfy_kitchen.tensor.base import (
    BaseLayoutParams, QuantizedLayout, QuantizedTensor, register_layout_op,
)

from .encoder import quantize_matrix
from .ops import _ACT_CODES, _sign_bytes, centered_eff_scale, fitq_dequantize, fitq_linear


def _sign_fingerprint(sign: torch.Tensor | None) -> bytes | None:
    if sign is None:
        return None
    return hashlib.blake2b(sign.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes(), digest_size=16).digest()


class FITQLayout(QuantizedLayout):
    MIN_SM_VERSION = (8, 0)
    QUANTIZES_INPUT = False

    @dataclass(frozen=True)
    class Params(BaseLayoutParams):
        code: str
        unit: float
        rot_in: int
        rot_out: int
        sign_in: torch.Tensor | None = None
        sign_out: torch.Tensor | None = None
        eff_scale: torch.Tensor | None = None
        transposed: bool = False
        sign_in_key: bytes | None = None
        eff_scale_centered: torch.Tensor | None = None
        eff_scale_version: int | None = None

        def _tensor_fields(self):
            return [f.name for f in fields(self) if isinstance(getattr(self, f.name), torch.Tensor)]

        def copy_from(self, src, non_blocking=False):
            for field in fields(self):
                if field.name in ("eff_scale_centered", "eff_scale_version"):
                    continue
                value = getattr(src, field.name)
                current = getattr(self, field.name)
                if isinstance(value, torch.Tensor):
                    if current is not None and current.shape == value.shape and current.dtype == value.dtype:
                        current.copy_(value, non_blocking=non_blocking)
                        continue
                    value = value.to(device=self.scale.device, non_blocking=non_blocking, copy=True)
                object.__setattr__(self, field.name, value)
            # Re-derive centered scale from authoritative scale/eff_scale so derived buffers never drift.
            if self.eff_scale is not None:
                recomputed = centered_eff_scale(self.code, self.eff_scale)
                if recomputed is None:
                    object.__setattr__(self, "eff_scale_centered", None)
                elif (
                    self.eff_scale_centered is not None
                    and self.eff_scale_centered.shape == recomputed.shape
                    and self.eff_scale_centered.dtype == recomputed.dtype
                    and self.eff_scale_centered.device == recomputed.device
                ):
                    self.eff_scale_centered.copy_(recomputed, non_blocking=non_blocking)
                else:
                    object.__setattr__(self, "eff_scale_centered", recomputed)
                ver = None if self.eff_scale.is_inference() else self.eff_scale._version
                object.__setattr__(self, "eff_scale_version", ver)
            else:
                object.__setattr__(self, "eff_scale_centered", None)
                object.__setattr__(self, "eff_scale_version", None)

        def clone(self):
            cloned = super().clone()
            if cloned.eff_scale is not None:
                recomputed = centered_eff_scale(cloned.code, cloned.eff_scale)
                ver = None if cloned.eff_scale.is_inference() else cloned.eff_scale._version
                object.__setattr__(cloned, "eff_scale_centered", recomputed)
                object.__setattr__(cloned, "eff_scale_version", ver)
            else:
                object.__setattr__(cloned, "eff_scale_centered", None)
                object.__setattr__(cloned, "eff_scale_version", None)
            return cloned

        def to_device(self, device, non_blocking=False):
            moved = super().to_device(device, non_blocking=non_blocking)
            if moved.eff_scale is not None:
                recomputed = centered_eff_scale(moved.code, moved.eff_scale)
                ver = None if moved.eff_scale.is_inference() else moved.eff_scale._version
                object.__setattr__(moved, "eff_scale_centered", recomputed)
                object.__setattr__(moved, "eff_scale_version", ver)
            return moved

    @classmethod
    def quantize(cls, tensor, *, code="t4", unit=None, rot_in=None, rot_out=1,
                 sign_in=None, sign_out=None, stochastic_rounding=None,
                 scale=None, inplace_ops=False):
        q = quantize_matrix(tensor, code, unit=unit, rot_in=rot_in, rot_out=rot_out,
                            sign_in=_sign_bytes(sign_in), sign_out=_sign_bytes(sign_out),
                            seed=int(stochastic_rounding or 0))
        sign_in_t = None if q.sign_in is None else q.sign_in.view(torch.int32)
        sign_out_t = None if q.sign_out is None else q.sign_out.view(torch.int32)
        eff_scale = q.s_row.float().mul_(q.unit)
        eff_scale_c = centered_eff_scale(q.code, eff_scale)
        eff_ver = None if eff_scale.is_inference() else eff_scale._version
        params = cls.Params(q.s_row, tensor.dtype, tuple(tensor.shape), q.code, q.unit,
                            q.rot_in, q.rot_out, sign_in_t, sign_out_t, eff_scale,
                            False, _sign_fingerprint(sign_in_t), eff_scale_c, eff_ver)
        return q.streams, params

    @classmethod
    def requantize_kwargs(cls, qtensor):
        p = qtensor.params
        return {name: getattr(p, name) for name in
                ("code", "unit", "rot_in", "rot_out", "sign_in", "sign_out")}

    @classmethod
    def dequantize(cls, qdata, params):
        p = params
        return fitq_dequantize(qdata, p.scale, p.code, p.unit, p.rot_in, p.rot_out,
                               p.sign_in, p.sign_out, p.orig_dtype)

    @classmethod
    def get_plain_tensors(cls, qtensor):
        return (qtensor._qdata, *(getattr(qtensor.params, f) for f in qtensor.params._tensor_fields()))

    @classmethod
    def state_dict_tensors(cls, qdata, params):
        result = {"weight": qdata, "weight_scale": params.scale}
        for name in ("sign_in", "sign_out"):
            value = getattr(params, name)
            if value is not None:
                result[f"weight_{name}"] = value
        return result

    @classmethod
    def linear_input_act(cls, weight, x, bias=None, input_act=None,
                         input_act_weight=None, input_act_eps=0.0,
                         residual=None, residual_scale=None):
        p = weight.params
        if (input_act not in _ACT_CODES or input_act_weight is not None
                or p.transposed or isinstance(x, QuantizedTensor)):
            return NotImplemented
        return fitq_linear(x, weight._qdata, p.scale, p.code, p.unit, p.rot_in, p.rot_out,
                           p.sign_in, p.sign_out, bias=bias, input_act=input_act,
                           residual=residual, residual_scale=residual_scale,
                           eff_scale=p.eff_scale, sign_in_key=p.sign_in_key,
                           eff_scale_centered=p.eff_scale_centered,
                           eff_scale_version=p.eff_scale_version)


def _is_fitq(weight):
    return isinstance(weight, QuantizedTensor) and issubclass(weight.layout_cls, FITQLayout)


def _transpose_weight(weight):
    p = replace(weight.params, orig_shape=tuple(reversed(weight.shape)),
                transposed=not weight.params.transposed)
    return weight._copy_with(params=p)


@register_layout_op(torch.ops.aten.t.default, FITQLayout)
def _transpose(qt, args, kwargs):
    return _transpose_weight(qt)


@register_layout_op(torch.ops.aten.linear.default, FITQLayout)
def _linear(qt, args, kwargs):
    x, weight = args[:2]
    if _is_fitq(weight):
        bias = args[2] if len(args) > 2 else kwargs.get("bias")
        result = FITQLayout.linear_input_act(weight, x, bias)
        if result is not NotImplemented:
            return result
    return QuantizedTensor._dequant_and_fallback(torch.ops.aten.linear.default, args, kwargs)


@register_layout_op(torch.ops.aten.mm.default, FITQLayout)
def _mm(qt, args, kwargs):
    x, weight = args
    if _is_fitq(weight) and weight.params.transposed:
        result = FITQLayout.linear_input_act(_transpose_weight(weight), x)
        if result is not NotImplemented:
            return result
    return QuantizedTensor._dequant_and_fallback(torch.ops.aten.mm.default, args, kwargs)


@register_layout_op(torch.ops.aten.addmm.default, FITQLayout)
def _addmm(qt, args, kwargs):
    bias, x, weight = args
    if (_is_fitq(weight) and weight.params.transposed and not isinstance(bias, QuantizedTensor)
            and bias.ndim == 1 and bias.shape[0] == weight.shape[1]
            and kwargs.get("alpha", 1) == kwargs.get("beta", 1) == 1):
        result = FITQLayout.linear_input_act(_transpose_weight(weight), x, bias)
        if result is not NotImplemented:
            return result
    return QuantizedTensor._dequant_and_fallback(torch.ops.aten.addmm.default, args, kwargs)
