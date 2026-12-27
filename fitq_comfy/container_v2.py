# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 IHaBiS02 / comfyui-fitq contributors
# Implements the FITQ 2.0 Container v2 sharded safetensors reader & verifier
# directly from Morrowmake/fitq FORMAT.md (Copyright 2026 Morrowmake, CC BY 4.0 / Apache-2.0).
"""Standalone FITQ 2.0 Container v2 (`fitq_manifest.json` + sharded `.safetensors`) reader."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct

import numpy as np

from .spec import (
    CODE_SPECS_V1,
    CODE_SPECS_V2,
    decode_ring,
    decode_tiles,
    logical_weights_sha256_v2,
    packed_weight_f32,
    ring_word_counts,
    tiles_input_to_row_major,
    unpack_sign_bits,
)

MANIFEST_NAME = "fitq_manifest.json"
SAFETENSORS_EXT = ".safetensors"
TILE_ORDER_V2 = "input_major"
ALIGN_V2 = 256
SHARD_ALIGN_V2 = 16384
PAD_TENSOR_PREFIX = "__fitq_pad_"
SHARD_PAD_TENSOR = "__fitq_shard_pad"
_ALIGNED_PART_SUFFIXES = (".streams", ".q", ".s_row", ".scales")
KNOWN_REQUIRED_FEATURES_V2 = frozenset()

_COMMON_KEYS = {"kind", "layer", "role", "shape", "parts", "shard"}
_KIND_KEYS_V2 = {
    "packed": {"code", "effort", "unit", "rot_in", "rot_out", "sign_in", "tile_order"},
    "plain8": {"rot_in", "rot_out", "sign_in"},
    "int8row": set(),
    "packedrow": {"code", "effort", "unit"},
    "exact": {"dtype"},
    "signs": {"n", "block"},
}
_DTYPES = {
    "BOOL": (1, "u1"), "U8": (1, "u1"), "I8": (1, "i1"),
    "U16": (2, "<u2"), "I16": (2, "<i2"), "U32": (4, "<u4"), "I32": (4, "<i4"),
    "U64": (8, "<u8"), "I64": (8, "<i8"), "F16": (2, "<f2"), "BF16": (2, "<u2"),
    "F32": (4, "<f4"), "F64": (8, "<f8"), "F8_E4M3": (1, "u1"), "F8_E5M2": (1, "u1"),
}


class RefusedV2(ValueError):
    """Raised when a FITQ 2.0 Container v2 checkpoint violates a normative FORMAT.md rule."""


def _refuse(field: str, why: str) -> None:
    raise RefusedV2(f"{field}: {why}")


def _is_int(x) -> bool:
    return type(x) is int


def _is_pow2(x) -> bool:
    return _is_int(x) and x >= 1 and (x & (x - 1)) == 0


def _pairs_no_dup(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"duplicate key {k!r}")
        d[k] = v
    return d


def _bad_const(name):
    raise ValueError(f"non-JSON constant {name}")


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def _is_pad_name(name: str) -> bool:
    return name == SHARD_PAD_TENSOR or name.startswith(PAD_TENSOR_PREFIX)


def _index_name_for_shards(shards: list) -> str:
    fn = str(shards[0]["file"])
    m = re.match(r"^(.+?)-\d{5}-of-\d{5}\.safetensors$", fn)
    if m:
        return f"{m.group(1)}{SAFETENSORS_EXT}.index.json"
    if fn.endswith(SAFETENSORS_EXT):
        return f"{fn[:-len(SAFETENSORS_EXT)]}{SAFETENSORS_EXT}.index.json"
    return "model.safetensors.index.json"


_JSON_DEC = json.JSONDecoder()


def _ws(s: str, i: int) -> int:
    while i < len(s) and s[i] in " \t\n\r":
        i += 1
    return i


def _object_spans(s: str, i: int) -> dict[str, tuple[int, int]]:
    if s[i] != "{":
        raise ValueError("object expected")
    out: dict[str, tuple[int, int]] = {}
    i = _ws(s, i + 1)
    if s[i] == "}":
        return out
    while True:
        key, i = _JSON_DEC.raw_decode(s, i)
        i = _ws(s, i)
        if s[i] != ":":
            raise ValueError("':' expected")
        a = _ws(s, i + 1)
        _, b = _JSON_DEC.raw_decode(s, a)
        out[key] = (a, b)
        i = _ws(s, b)
        if s[i] == "}":
            return out
        if s[i] != ",":
            raise ValueError("',' or '}' expected")
        i = _ws(s, i + 1)


def _f8_table(ebits: int, mbits: int, bias: int, e4m3: bool) -> np.ndarray:
    out = np.empty(256, dtype=np.float32)
    for v in range(256):
        s = -1.0 if v & 0x80 else 1.0
        e = (v >> mbits) & ((1 << ebits) - 1)
        m = v & ((1 << mbits) - 1)
        if e4m3 and e == 15 and m == 7:
            out[v] = np.nan
        elif not e4m3 and e == 31:
            out[v] = s * np.inf if m == 0 else np.nan
        elif e == 0:
            out[v] = s * m * 2.0 ** (1 - bias - mbits)
        else:
            out[v] = s * (1 + m / (1 << mbits)) * 2.0 ** (e - bias)
    return out


_F8_E4M3 = _f8_table(4, 3, 7, True)
_F8_E5M2 = _f8_table(5, 2, 15, False)


def _fwht_f64(x: np.ndarray, b: int) -> np.ndarray:
    m, n = x.shape
    y = x.reshape(m, n // b, b)
    h = 1
    while h < b:
        y = y.reshape(m, n // b, b // (2 * h), 2, h)
        a, c = y[:, :, :, 0, :], y[:, :, :, 1, :]
        y = np.stack((a + c, a - c), axis=3)
        h *= 2
    return y.reshape(m, n) / math.sqrt(b)


def _unrotate_f64_to_f32(wt: np.ndarray, signs_in, b_in: int, signs_out, b_out: int) -> np.ndarray:
    x = wt.astype(np.float64)
    if b_in > 1:
        x = _fwht_f64(x, b_in)
        x *= signs_in.astype(np.float64)[None, :]
    if b_out > 1:
        x = np.ascontiguousarray(_fwht_f64(np.ascontiguousarray(x.T), b_out).T)
        x *= signs_out.astype(np.float64)[:, None]
    return x.astype(np.float32)


def _row_words_v2(d: int, code: str) -> int:
    spec = CODE_SPECS_V2[code]
    nfull, r = divmod(d, 256)
    if r == 0:
        return nfull * spec.W
    wc, wf = ring_word_counts(spec, r)
    return nfull * spec.W + wc + wf


class FitqV2File:
    """Open and normatively verify a FITQ 2.0 Container v2 sharded safetensors checkpoint."""

    def __init__(self, path: str | os.PathLike, *, verify_hashes: bool = True, allow_trim: bool = False):
        p = str(path)
        if os.path.isdir(p):
            self.folder = p
            man = os.path.join(p, MANIFEST_NAME)
            if not os.path.isfile(man):
                _refuse("folder", f"missing {MANIFEST_NAME} in {p}")
            self.path = man
        else:
            self.folder = os.path.dirname(os.path.abspath(p))
            self.path = p
            if self.path.endswith(SAFETENSORS_EXT) and os.path.isfile(os.path.join(self.folder, MANIFEST_NAME)):
                self.path = os.path.join(self.folder, MANIFEST_NAME)

        with open(self.path, "rb") as f:
            self.text = f.read()
        try:
            hdr = json.loads(self.text.decode("utf-8"), object_pairs_hook=_pairs_no_dup, parse_constant=_bad_const)
        except (UnicodeDecodeError, ValueError) as e:
            _refuse("manifest JSON", str(e))
        if type(hdr) is not dict:
            _refuse("manifest", "not a JSON object")
        want_top = {"format", "meta", "tensors", "tile_order", "version"}
        if set(hdr) != want_top:
            _refuse("manifest keys", f"{sorted(hdr)} != {sorted(want_top)}")
        if hdr["format"] != "FITQ":
            _refuse("format", f"{hdr['format']!r} != 'FITQ'")
        if not _is_int(hdr["version"]) or hdr["version"] != 2:
            _refuse("version", f"{hdr['version']!r} != 2")
        if hdr["tile_order"] != TILE_ORDER_V2:
            _refuse("tile_order", f"{hdr['tile_order']!r} != {TILE_ORDER_V2!r}")
        if type(hdr["meta"]) is not dict or type(hdr["tensors"]) is not dict or not hdr["tensors"]:
            _refuse("manifest", "invalid meta or empty tensors")

        self.version = 2
        self.tile_order = TILE_ORDER_V2
        self.meta = hdr["meta"]
        self.tensors = hdr["tensors"]
        self.snapshot = self.meta.get("snapshot", "2.0")
        if self.snapshot not in ("2.0", "2.0-dev"):
            _refuse("meta.snapshot", f"unsupported snapshot {self.snapshot!r}")

        self._check_meta(allow_trim=allow_trim)
        self._shard_mmaps: list[np.memmap] = []
        self._shard_headers: list[dict] = []
        self._shard_offsets: list[int] = []
        self._part_locs: dict[str, dict[str, tuple[int, int]]] = {}

        for sm in self.shards:
            sp = os.path.join(self.folder, sm["file"])
            if not os.path.isfile(sp):
                _refuse("meta.shards", f"missing shard file {sm['file']!r}")
            sz = os.path.getsize(sp)
            if sz != sm["bytes"]:
                _refuse("meta.shards", f"shard {sm['file']!r} size {sz} != {sm['bytes']}")
            doff, st_hdr, pad_spans = self._read_st_header(sp, sz, sm["file"])
            if doff != sm["data_offset"]:
                _refuse("meta.shards", f"shard {sm['file']!r} data_offset {doff} != {sm['data_offset']}")
            mm = np.memmap(sp, dtype=np.uint8, mode="r")
            for ps, pe, pn in pad_spans:
                if np.any(mm[ps:pe]):
                    _refuse("meta.shards", f"non-zero pad bytes in {sm['file']!r} ({pn})")
            self._shard_mmaps.append(mm)
            self._shard_headers.append(st_hdr)
            self._shard_offsets.append(doff)

        for name in sorted(self.tensors):
            self._check_record(name, self.tensors[name])
        self._check_layout()
        self._check_integrity(verify_hashes)
        self._check_source_files()
        for name in sorted(self.tensors):
            self._check_values(name, self.tensors[name])

    def _check_meta(self, *, allow_trim: bool) -> None:
        meta = self.meta
        mn = meta.get("names")
        if (type(mn) is not dict or set(mn) != {"embedding", "experts", "head", "layers"}
                or not all(type(mn[k]) is str and mn[k] for k in mn)):
            _refuse("meta.names", "missing or malformed")
        for forb in ("sizes", "stats"):
            if forb in meta:
                _refuse(f"meta.{forb}", "forbidden in FITQ 2.0 manifest")
        if "required_features" in meta:
            rf = meta["required_features"]
            if not (type(rf) is list and all(type(x) is str and x for x in rf) and rf == sorted(set(rf))):
                _refuse("meta.required_features", f"malformed: {rf!r}")
            unknown = [x for x in rf if x not in KNOWN_REQUIRED_FEATURES_V2]
            if unknown:
                _refuse("meta.required_features", f"unsupported required feature(s): {unknown}")
        if "partial" not in meta:
            _refuse("meta.partial", "missing")
        if meta.get("trim") is not None and not allow_trim:
            _refuse("meta.trim", "trimmed checkpoint refused")
        if "a8_block_size" in meta:
            a8 = meta["a8_block_size"]
            if a8 is not None and not (_is_pow2(a8) and a8 >= 16):
                _refuse("meta.a8_block_size", f"invalid a8_block_size {a8!r}")
        self.a8_block_size = meta.get("a8_block_size", 128)
        shards = meta.get("shards")
        if type(shards) is not list or not shards:
            _refuse("meta.shards", "missing or empty")
        for idx, sm in enumerate(shards):
            if type(sm) is not dict:
                _refuse(f"meta.shards[{idx}]", "not an object")
            if not _is_int(sm.get("bytes")) or sm["bytes"] <= 0 or (sm["bytes"] % SHARD_ALIGN_V2) != 0:
                _refuse(f"meta.shards[{idx}].bytes", "must be positive multiple of 16384")
            if not _is_int(sm.get("data_offset")) or sm["data_offset"] <= 0 or (sm["data_offset"] % ALIGN_V2) != 0:
                _refuse(f"meta.shards[{idx}].data_offset", "must be 256-byte aligned")
        self.shards = list(shards)

    def _read_st_header(self, sp: str, sz: int, label: str):
        if sz < 8 or (sz % SHARD_ALIGN_V2) != 0:
            _refuse("meta.shards", f"{label}: invalid shard size {sz}")
        with open(sp, "rb") as sf:
            (hlen,) = struct.unpack("<Q", sf.read(8))
            doff = 8 + hlen
            if hlen == 0 or doff > sz or (doff % ALIGN_V2) != 0:
                _refuse("meta.shards", f"{label}: invalid header len {hlen} / offset {doff}")
            raw = sf.read(hlen)
        st_hdr = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs_no_dup, parse_constant=_bad_const)
        smeta = st_hdr.get("__metadata__")
        if type(smeta) is not dict or smeta.get("format") != "fitq" or smeta.get("tile_order") != TILE_ORDER_V2:
            _refuse("meta.shards", f"{label}: missing FITQ 2.0 __metadata__")
        data_len = sz - doff
        spans, pad_spans = [], []
        for k, v in st_hdr.items():
            if k == "__metadata__":
                continue
            dt, sh, offs = v["dtype"], v["shape"], v["data_offsets"]
            nb = offs[1] - offs[0]
            if nb != math.prod(sh) * _DTYPES[dt][0]:
                _refuse("meta.shards", f"{label}.{k}: byte span mismatch")
            if _is_pad_name(k):
                pad_spans.append((doff + offs[0], doff + offs[1], k))
            elif (nb >= ALIGN_V2 or k.endswith(_ALIGNED_PART_SUFFIXES)) and (offs[0] % ALIGN_V2 != 0):
                _refuse("meta.shards", f"{label}.{k}: offset {offs[0]} not 256-byte aligned")
            spans.append((offs[0], offs[1], k))
        spans.sort()
        pos = 0
        for s0, s1, k in spans:
            if s0 != pos:
                _refuse("meta.shards", f"{label}.{k}: non-contiguous offset {s0} != {pos}")
            pos = s1
        if pos != data_len:
            _refuse("meta.shards", f"{label}: data end {pos} != {data_len}")
        return doff, st_hdr, pad_spans

    @staticmethod
    def _part_spec(name: str, rec: dict, pn: str):
        kind, shape = rec["kind"], rec["shape"]
        if kind == "exact" and pn == "data":
            return name, rec["dtype"], list(shape), math.prod(shape) * _DTYPES[rec["dtype"]][0]
        if kind == "signs" and pn == "bits":
            nw = (rec["n"] + 31) // 32
            return f"{name}.signs", "U32", [nw], 4 * nw
        if kind == "packed":
            n, k = shape
            if pn == "streams":
                w = CODE_SPECS_V2[rec["code"]].W
                return f"{name}.streams", "U32", [k // 16, n // 16, w], (k // 16) * (n // 16) * w * 4
            if pn == "s_row":
                return f"{name}.s_row", "F32", [n], 4 * n
            if pn == "out_signs":
                nw = (n + 31) // 32
                return f"{name}.out_signs", "U32", [nw], 4 * nw
        if kind == "plain8":
            n, k = shape
            if pn == "u8":
                return f"{name}.q", "U8", [n, k], n * k
            if pn == "s_row":
                return f"{name}.s_row", "F32", [n], 4 * n
            if pn == "out_signs":
                nw = (n + 31) // 32
                return f"{name}.out_signs", "U32", [nw], 4 * nw
        if kind == "int8row":
            r, d = shape
            if pn == "u8":
                return f"{name}.q", "U8", [r, d], r * d
            if pn == "scale":
                return f"{name}.scales", "F16", [r], 2 * r
        if kind == "packedrow":
            r, d = shape
            if pn == "streams":
                rw = _row_words_v2(d, rec["code"])
                return f"{name}.streams", "U32", [r, rw], 4 * r * rw
            if pn == "scale":
                return f"{name}.scales", "F16", [r], 2 * r
        _refuse(f"tensors[{name!r}].parts[{pn!r}]", f"invalid part for kind {kind!r}")

    def _check_record(self, name: str, rec: dict) -> None:
        kind = rec.get("kind")
        if kind not in _KIND_KEYS_V2:
            _refuse(f"tensors[{name!r}].kind", f"unknown kind {kind!r}")
        want = _COMMON_KEYS | _KIND_KEYS_V2[kind]
        if set(rec) != want:
            _refuse(f"tensors[{name!r}]", f"keys {sorted(rec)} != {sorted(want)}")
        if "code" in rec:
            c = rec["code"]
            if c in CODE_SPECS_V1:
                _refuse(f"tensors[{name!r}].code", f"legacy FITQ 1.0 code {c!r} is illegal in container v2")
            if c not in CODE_SPECS_V2:
                _refuse(f"tensors[{name!r}].code", f"unknown v2 code {c!r}")
        if kind == "packed" and rec["tile_order"] != TILE_ORDER_V2:
            _refuse(f"tensors[{name!r}].tile_order", f"{rec['tile_order']!r} != {TILE_ORDER_V2!r}")

    def _check_layout(self) -> None:
        expected_wm: dict[str, str] = {}
        for name in sorted(self.tensors):
            rec = self.tensors[name]
            si = rec["shard"]
            st_hdr = self._shard_headers[si]
            doff = self._shard_offsets[si]
            fname = self.shards[si]["file"]
            locs = {}
            for pn, st_name in sorted(rec["parts"].items()):
                if st_name not in st_hdr or _is_pad_name(st_name):
                    _refuse(f"tensors[{name!r}].parts[{pn!r}]", f"missing {st_name!r} in {fname!r}")
                ent = st_hdr[st_name]
                s0, s1 = ent["data_offsets"]
                wnm, wdt, wsh, wnb = self._part_spec(name, rec, pn)
                if st_name != wnm or ent["dtype"] != wdt or ent["shape"] != wsh or (s1 - s0) != wnb:
                    _refuse(f"tensors[{name!r}].parts[{pn!r}]", f"part mismatch for {st_name!r}")
                locs[pn] = (doff + s0, s1 - s0)
                expected_wm[st_name] = fname
            self._part_locs[name] = locs
        idx_p = os.path.join(self.folder, _index_name_for_shards(self.shards))
        if not os.path.isfile(idx_p):
            _refuse("index", f"missing {_index_name_for_shards(self.shards)!r}")
        with open(idx_p, encoding="utf-8") as fi:
            idx_doc = json.load(fi)
        if idx_doc.get("weight_map") != expected_wm:
            _refuse("index", "weight_map does not match manifest")

    def part(self, name: str, pn: str) -> np.ndarray:
        rec = self.tensors[name]
        off, nb = self._part_locs[name][pn]
        return self._shard_mmaps[rec["shard"]][off:off + nb]

    def _check_integrity(self, verify_hashes: bool) -> None:
        meta = self.meta
        ts = meta["tensor_sha256"]
        s = self.text.decode("latin-1")
        top = _object_spans(s, _ws(s, 0))
        msp = _object_spans(s, top["meta"][0])
        a, b = msp["signature"]
        got_sig = hashlib.sha256(self.text[:a + 1] + b"0" * 64 + self.text[b - 1:]).hexdigest()
        if meta["signature"] != got_sig:
            _refuse("meta.signature", f"{meta['signature']!r} != {got_sig!r}")
        self.weights_sha256 = logical_weights_sha256_v2(ts, self.tensors)
        if meta["weights_sha256"] != self.weights_sha256:
            _refuse("meta.weights_sha256", f"{meta['weights_sha256']!r} != {self.weights_sha256!r}")
        if not verify_hashes:
            return
        for sm in self.shards:
            got_s = _sha256_file(os.path.join(self.folder, sm["file"]))
            if got_s != sm["sha256"]:
                _refuse(f"meta.shards[{sm['file']!r}].sha256", "shard digest mismatch")
        for name in sorted(self.tensors):
            h = hashlib.sha256()
            for pn in sorted(self.tensors[name]["parts"]):
                h.update(self.part(name, pn).data)
            if ts[name] != h.hexdigest():
                _refuse(f"meta.tensor_sha256[{name!r}]", "tensor digest mismatch")

    def _check_source_files(self) -> None:
        sf = self.meta.get("source_files") or {}
        for fn, ent in sorted(sf.items()):
            p = os.path.join(self.folder, fn)
            if not os.path.isfile(p) or os.path.getsize(p) != ent["bytes"] or _sha256_file(p) != ent["sha256"]:
                _refuse(f"meta.source_files[{fn!r}]", "source file missing or digest mismatch")
        self.source_files = sf

    def _check_values(self, name: str, rec: dict) -> None:
        if "s_row" in rec["parts"]:
            u = self.part(name, "s_row").view("<u4")
            exp = (u >> np.uint32(23)) & np.uint32(0xFF)
            if np.any(exp == 0xFF) or np.any(exp == 0):
                _refuse(f"tensors[{name!r}].s_row", "FP32 row scale must be finite normal")
        if "scale" in rec["parts"]:
            b = self.part(name, "scale").view("<u2")
            if np.any((b & 0x7C00) == 0x7C00) or np.any((b & 0x7FFF) == 0):
                _refuse(f"tensors[{name!r}].scale", "FP16 scale must be finite non-zero")
        for pn in ("out_signs", "bits"):
            if pn in rec["parts"]:
                unpack_sign_bits(self.part(name, pn), rec["shape"][0])
        if rec["kind"] == "exact" and rec["dtype"] == "BOOL" and np.any(self.part(name, "data") > 1):
            _refuse(f"tensors[{name!r}].data", "BOOL byte must be 0 or 1")

    def signs(self, name: str) -> np.ndarray:
        """Return +-1 int8 signs vector for a `signs` tensor."""
        return unpack_sign_bits(self.part(name, "bits"), self.tensors[name]["n"])

    def decode(self, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decode tensor `name` returning `(stored, rotated_f32, orig_f32)`."""
        rec = self.tensors[name]
        kind, shape = rec["kind"], rec["shape"]
        if kind == "exact":
            dt = rec["dtype"]
            a = np.ascontiguousarray(self.part(name, "data")).view(_DTYPES[dt][1]).reshape(shape)
            if dt == "BF16":
                v = (a.astype(np.uint32) << np.uint32(16)).view(np.float32)
            elif dt == "F8_E4M3":
                v = _F8_E4M3[a]
            elif dt == "F8_E5M2":
                v = _F8_E5M2[a]
            else:
                v = a.astype(np.float32)
            return a, v, v
        if kind == "signs":
            s = self.signs(name)
            neg = (s < 0).astype(np.uint8)
            f = s.astype(np.float32)
            return neg, f, f
        if kind == "int8row":
            r, d = shape
            u8 = np.ascontiguousarray(self.part(name, "u8")).reshape(r, d)
            sc = np.ascontiguousarray(self.part(name, "scale")).view("<f2").astype(np.float32)
            w = (u8.astype(np.float32) - np.float32(128.0)) * sc[:, None]
            return u8, w, w
        if kind == "packedrow":
            r, d = shape
            code = rec["code"]
            spec = CODE_SPECS_V2[code]
            rw = _row_words_v2(d, code)
            words = np.ascontiguousarray(self.part(name, "streams")).view("<u4").reshape(r, rw)
            nfull, rem = divmod(d, 256)
            pieces = []
            if nfull:
                q_full = decode_tiles(spec, words[:, :spec.W * nfull].reshape(-1, spec.W)).reshape(r, 256 * nfull)
                pieces.append(q_full)
            if rem:
                q_rem = np.stack([decode_ring(spec, words[ri, spec.W * nfull:], rem) for ri in range(r)], axis=0)
                pieces.append(q_rem)
            q = np.concatenate(pieces, axis=1) if len(pieces) > 1 else pieces[0]
            sc = np.ascontiguousarray(self.part(name, "scale")).view("<f2").astype(np.float32)
            w = packed_weight_f32(spec, q, rec["unit"], sc)
            return q, w, w
        if kind == "plain8":
            n, k = shape
            u8 = np.ascontiguousarray(self.part(name, "u8")).reshape(n, k)
            s_row = np.ascontiguousarray(self.part(name, "s_row")).view("<f4")
            w_rot = (u8.astype(np.float32) - np.float32(128.0)) * s_row[:, None]
            sig_in = self.signs(rec["sign_in"]) if rec["rot_in"] > 1 else None
            sig_out = unpack_sign_bits(self.part(name, "out_signs"), n) if rec["rot_out"] > 1 else None
            w_orig = _unrotate_f64_to_f32(w_rot, sig_in, rec["rot_in"], sig_out, rec["rot_out"])
            return u8, w_rot, w_orig
        # kind == "packed"
        n, k = shape
        code = rec["code"]
        spec = CODE_SPECS_V2[code]
        raw_knw = np.ascontiguousarray(self.part(name, "streams")).view("<u4").reshape(k // 16, n // 16, spec.W)
        row_major = tiles_input_to_row_major(raw_knw, n, k, spec).reshape(-1, spec.W)
        tiles = decode_tiles(spec, row_major)
        q = tiles.reshape(n // 16, k // 16, 16, 16).transpose(0, 2, 1, 3).reshape(n, k)
        s_row = np.ascontiguousarray(self.part(name, "s_row")).view("<f4")
        w_rot = packed_weight_f32(spec, q, rec["unit"], s_row)
        sig_in = self.signs(rec["sign_in"]) if rec["rot_in"] > 1 else None
        sig_out = unpack_sign_bits(self.part(name, "out_signs"), n) if rec["rot_out"] > 1 else None
        w_orig = _unrotate_f64_to_f32(w_rot, sig_in, rec["rot_in"], sig_out, rec["rot_out"])
        return q, w_rot, w_orig


def load_packed_for_fitq_layout(folder: str | os.PathLike | FitqV2File, tensor_name: str, *, device="cpu") -> dict:
    """Load one FITQ 2.0 `packed` tensor into row-major tensors ready for `fitq_linear` / `FITQLayout`."""
    import torch

    fq = folder if isinstance(folder, FitqV2File) else FitqV2File(folder)
    rec = fq.tensors[tensor_name]
    if rec["kind"] != "packed":
        raise ValueError(f"{tensor_name!r} has kind={rec['kind']!r}, expected 'packed'")
    n, k = rec["shape"]
    code = rec["code"]
    spec = CODE_SPECS_V2[code]
    raw_knw = np.ascontiguousarray(fq.part(tensor_name, "streams")).view("<u4").reshape(k // 16, n // 16, spec.W)
    streams_rm = tiles_input_to_row_major(raw_knw, n, k, spec).view(np.int32)
    s_row = np.ascontiguousarray(fq.part(tensor_name, "s_row")).view("<f4").copy()
    sign_in = None
    if rec["rot_in"] > 1:
        sign_in = torch.from_numpy(np.ascontiguousarray(fq.part(rec["sign_in"], "bits")).view(np.int32).copy()).to(device)
    sign_out = None
    if rec["rot_out"] > 1:
        sign_out = torch.from_numpy(np.ascontiguousarray(fq.part(tensor_name, "out_signs")).view(np.int32).copy()).to(device)
    return {
        "streams": torch.from_numpy(streams_rm.copy()).to(device),
        "s_row": torch.from_numpy(s_row).to(device),
        "code": code,
        "unit": float(rec["unit"]),
        "rot_in": int(rec["rot_in"]),
        "rot_out": int(rec["rot_out"]),
        "sign_in": sign_in,
        "sign_out": sign_out,
        "a8_block_size": fq.a8_block_size,
        "shape": (n, k),
    }
