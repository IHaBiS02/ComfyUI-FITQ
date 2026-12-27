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
        scale_version: int | None = None
        sign_in_version: int | None = None
        a8_block_size: int | None = None

        def _tensor_fields(self):
            return [f.name for f in fields(self) if isinstance(getattr(self, f.name), torch.Tensor)]

        def _refresh_derived(self, non_blocking=False):
            # Re-derive eff_scale and centered scale directly from authoritative self.scale + unit.
            re_eff = self.scale.float().mul_(self.unit)
            if (
                self.eff_scale is not None
                and self.eff_scale.shape == re_eff.shape
                and self.eff_scale.dtype == re_eff.dtype
                and self.eff_scale.device == re_eff.device
            ):
                self.eff_scale.copy_(re_eff, non_blocking=non_blocking)
            else:
                object.__setattr__(self, "eff_scale", re_eff)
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
            eff_ver = None if self.eff_scale.is_inference() else self.eff_scale._version
            scale_ver = None if self.scale.is_inference() else self.scale._version
            sign_ver = (
                None if (self.sign_in is None or self.sign_in.is_inference())
                else self.sign_in._version
            )
            object.__setattr__(self, "eff_scale_version", eff_ver)
            object.__setattr__(self, "scale_version", scale_ver)
            object.__setattr__(self, "sign_in_version", sign_ver)
            object.__setattr__(self, "sign_in_key", _sign_fingerprint(self.sign_in))

        def copy_from(self, src, non_blocking=False):
            skip = ("eff_scale", "eff_scale_centered", "eff_scale_version", "scale_version", "sign_in_version", "sign_in_key")
            for field in fields(self):
                if field.name in skip:
                    continue
                value = getattr(src, field.name)
                current = getattr(self, field.name)
                if isinstance(value, torch.Tensor):
                    if current is not None and current.shape == value.shape and current.dtype == value.dtype:
                        current.copy_(value, non_blocking=non_blocking)
                        continue
                    value = value.to(device=self.scale.device, non_blocking=non_blocking, copy=True)
                object.__setattr__(self, field.name, value)
            self._refresh_derived(non_blocking=non_blocking)

        def clone(self):
            cloned = super().clone()
            cloned._refresh_derived()
            return cloned

        def to_device(self, device):
            moved = super().to_device(device)
            moved._refresh_derived()
            return moved

    @classmethod
    def quantize(cls, tensor, *, code="t4", unit=None, rot_in=None, rot_out=1,
                 sign_in=None, sign_out=None, stochastic_rounding=None,
                 scale=None, inplace_ops=False, a8_block_size=None, starts=1):
        q = quantize_matrix(tensor, code, unit=unit, rot_in=rot_in, rot_out=rot_out,
                            sign_in=_sign_bytes(sign_in), sign_out=_sign_bytes(sign_out),
                            seed=int(stochastic_rounding or 0), starts=starts)
        sign_in_t = None if q.sign_in is None else q.sign_in.view(torch.int32)
        sign_out_t = None if q.sign_out is None else q.sign_out.view(torch.int32)
        eff_scale = q.s_row.float().mul_(q.unit)
        eff_scale_c = centered_eff_scale(q.code, eff_scale)
        eff_ver = None if eff_scale.is_inference() else eff_scale._version
        scale_ver = None if q.s_row.is_inference() else q.s_row._version
        sign_ver = None if (sign_in_t is None or sign_in_t.is_inference()) else sign_in_t._version
        params = cls.Params(q.s_row, tensor.dtype, tuple(tensor.shape), q.code, q.unit,
                            q.rot_in, q.rot_out, sign_in_t, sign_out_t, eff_scale,
                            False, _sign_fingerprint(sign_in_t), eff_scale_c, eff_ver,
                            scale_ver, sign_ver, a8_block_size)
        return q.streams, params

    @classmethod
    def requantize_kwargs(cls, qtensor):
        p = qtensor.params
        kw = {name: getattr(p, name) for name in
              ("code", "unit", "rot_in", "rot_out", "sign_in", "sign_out")}
        if p.a8_block_size is not None:
            kw["a8_block_size"] = p.a8_block_size
        return kw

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
        scale_mutated = (
            p.scale_version is not None
            and not p.scale.is_inference()
            and p.scale._version != p.scale_version
        )
        eff_scale = None if (p.eff_scale is None or scale_mutated) else p.eff_scale
        eff_centered = None if (scale_mutated or p.scale.is_inference()) else p.eff_scale_centered
        eff_ver = None if (scale_mutated or p.scale.is_inference()) else p.eff_scale_version
        sign_stale = (
            p.sign_in is not None and (
                p.sign_in.is_inference()
                or p.sign_in_version is None
                or p.sign_in._version != p.sign_in_version
            )
        )
        sign_key = None if sign_stale else p.sign_in_key
        return fitq_linear(x, weight._qdata, p.scale, p.code, p.unit, p.rot_in, p.rot_out,
                           p.sign_in, p.sign_out, bias=bias, input_act=input_act,
                           residual=residual, residual_scale=residual_scale,
                           eff_scale=eff_scale, sign_in_key=sign_key,
                           eff_scale_centered=eff_centered,
                           eff_scale_version=eff_ver,
                           a8_block_size=p.a8_block_size)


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
