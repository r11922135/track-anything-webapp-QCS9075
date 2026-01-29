#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MobileSAM (TFLite) + TrackAnything (TFLite) Web App for QCS9075
"""

import os
import time
# 限制 NumPy/OpenBLAS/MKL 為單執行緒，大幅降低 CPU 使用率
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import math
import sys
import threading
import queue
from dataclasses import dataclass
from typing import Optional, List, Tuple, Dict, Any

import numpy as np
import cv2
# 限制 OpenCV 執行緒數以避免 CPU 暴衝
cv2.setNumThreads(1)
from flask import Flask, Response, request, jsonify

import gi
gi.require_version("Gst", "1.0")
gi.require_version("GLib", "2.0")
from gi.repository import Gst, GLib


# -----------------------
# Defaults / config
# -----------------------
DEFAULT_DEVICE = "/dev/video2"
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480
DEFAULT_FPS = 30
DEFAULT_HTTP_HOST = "0.0.0.0"
DEFAULT_HTTP_PORT = 5000

DEFAULT_MOBILESAM_DIR = "./models"
DEFAULT_TRACK_DIR = "./models"

MOBILESAM_ENCODER = "mobilesam-mobilesamencoder.tflite"
MOBILESAM_DECODER = "mobilesam-mobilesamdecoder.tflite"

TA_KEY_SHRINK = "track_anything-trackanythingencodekeywithshrinkage.tflite"
TA_VALUE = "track_anything-trackanythingencodevalue.tflite"
TA_SEGMENT = "track_anything-trackanythingsegment.tflite"
TA_KEY_NOSHRINK = "track_anything-trackanythingencodekeywithoutshrinkage.tflite"

QNN_DELEGATE_PATH = os.environ.get("QNN_DELEGATE_PATH", "libQnnTFLiteDelegate.so")
QNN_DELEGATE_OPTIONS = os.environ.get("QNN_DELEGATE_OPTIONS", "backend_type=htp")

MOBILESAM_NORM = os.environ.get("MOBILESAM_NORM", "sam").strip().lower()
MASK_THRESHOLD = float(os.environ.get("MASK_THRESHOLD", "0.0"))
POINTS_NORMALIZED = os.environ.get("POINTS_NORMALIZED", "0").strip() == "1"
ORIG_SIZE_ORDER = os.environ.get("ORIG_SIZE_ORDER", "hw").strip().lower()

TRACK_NORM = os.environ.get("TRACK_NORM", "imagenet").strip().lower()
TRACK_MASK_MODE = os.environ.get("TRACK_MASK_MODE", "argmax").strip().lower()
TRACK_PROB_TH = float(os.environ.get("TRACK_PROB_TH", "0.4"))

MEM_MAX_FRAMES = int(os.environ.get("MEM_MAX_FRAMES", "3"))
MEM_UPDATE_EVERY = int(os.environ.get("MEM_UPDATE_EVERY", "0"))
MEM_SOFTMAX_TOPK = int(os.environ.get("MEM_SOFTMAX_TOPK", "0"))

OVERLAY_ALPHA = float(os.environ.get("OVERLAY_ALPHA", "0.5"))

# 若要開啟追蹤 debug 模式，請設為 "1"
DEBUG_TRACK = os.environ.get("DEBUG_TRACK", "0").strip() == "1"


# -----------------------
# TFLite loader
# -----------------------
def _load_tflite_api():
    try:
        from tflite_runtime.interpreter import Interpreter, load_delegate
        class _T:
            Interpreter = Interpreter
            load_delegate = load_delegate
        return _T
    except Exception:
        pass
    try:
        import tensorflow as tf
        class _T:
            Interpreter = tf.lite.Interpreter
            load_delegate = tf.lite.experimental.load_delegate
        return _T
    except Exception as e:
        raise RuntimeError("No TFLite runtime found") from e

tflite = _load_tflite_api()


def load_qnn_delegate():
    opts = {}
    for part in QNN_DELEGATE_OPTIONS.split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            opts[k.strip()] = v.strip()
    return tflite.load_delegate(QNN_DELEGATE_PATH, opts)


def _summarize_io(details: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for d in details:
        shape_val = d.get("shape", [])
        if hasattr(shape_val, "tolist"):
            shape_val = shape_val.tolist()
        else:
            shape_val = list(shape_val)
        shape_val = [int(x) for x in shape_val]
        idx = int(d.get("index")) if d.get("index") is not None else -1
        out.append({
            "name": d.get("name"),
            "index": idx,
            "shape": shape_val,
            "dtype": str(d.get("dtype")),
        })
    return out


class LiteModel:
    def __init__(self, model_path: str, delegate=None):
        self.model_path = model_path
        self.interpreter = tflite.Interpreter(
            model_path=model_path,
            experimental_delegates=[delegate] if delegate else None
        )
        self.interpreter.allocate_tensors()
        self.inp = self.interpreter.get_input_details()
        self.out = self.interpreter.get_output_details()

    def invoke_by_index(self, feed: Dict[int, np.ndarray]) -> List[np.ndarray]:
        for idx, arr in feed.items():
            self.interpreter.set_tensor(idx, arr)
        self.interpreter.invoke()
        return [self.interpreter.get_tensor(d["index"]) for d in self.out]


# -----------------------
# Tensor helpers (簡化版)
# -----------------------
def to_nchw(x: np.ndarray) -> np.ndarray:
    """NHWC -> NCHW if needed, also squeeze 5D to 4D"""
    # 先處理 5D -> 4D (squeeze 掉多餘的維度)
    if x.ndim == 5:
        if x.shape[0] == 1 and x.shape[1] == 1:
            x = x[0]  # (1,1,C,H,W) -> (1,C,H,W)
        elif x.shape[0] == 1:
            x = x[0]  # (1,N,C,H,W) -> (N,C,H,W)
    
    if x.ndim == 4:
        # 判斷是否為 NHWC: 最後一維是小的 channel 數
        if x.shape[-1] in (1, 2, 3, 4, 64, 256, 512, 1024) and x.shape[1] not in (1, 2, 3, 4, 64, 256, 512, 1024):
            return np.transpose(x, (0, 3, 1, 2))
    return x


def to_nhwc(x: np.ndarray) -> np.ndarray:
    """NCHW -> NHWC if needed, also squeeze 5D to 4D"""
    # 先處理 5D -> 4D
    if x.ndim == 5:
        if x.shape[0] == 1 and x.shape[1] == 1:
            x = x[0]
        elif x.shape[0] == 1:
            x = x[0]
    
    if x.ndim == 4:
        if x.shape[1] in (1, 2, 3, 4, 64, 256, 512, 1024) and x.shape[-1] not in (1, 2, 3, 4, 64, 256, 512, 1024):
            return np.transpose(x, (0, 2, 3, 1))
    return x


def fit_tensor(x: np.ndarray, target_shape: List[int]) -> np.ndarray:
    """嘗試將 tensor 調整到目標形狀"""
    target = tuple(target_shape)
    if x.shape == target:
        return x
    
    # 嘗試 squeeze 多餘的維度
    squeezed = np.squeeze(x)
    if squeezed.shape == target:
        return squeezed
    
    # 嘗試 NCHW <-> NHWC 轉換
    if x.ndim == 4 and len(target) == 4:
        x_nchw = to_nchw(x)
        if x_nchw.shape == target:
            return x_nchw
        x_nhwc = to_nhwc(x)
        if x_nhwc.shape == target:
            return x_nhwc
    
    # 最後嘗試 reshape
    if np.prod(x.shape) == np.prod(target):
        return x.reshape(target)
    
    return x


def softmax_axis0(sim: np.ndarray) -> np.ndarray:
    m = np.max(sim, axis=0, keepdims=True)
    e = np.exp(sim - m)
    s = np.sum(e, axis=0, keepdims=True) + 1e-9
    return e / s


# -----------------------
# MobileSAM
# -----------------------
def normalize_rgb_mobilesam(img_rgb_u8: np.ndarray) -> np.ndarray:
    if MOBILESAM_NORM == "sam":
        mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
        return (img_rgb_u8.astype(np.float32) - mean) / std
    elif MOBILESAM_NORM == "imagenet":
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        return (img_rgb_u8.astype(np.float32) / 255.0 - mean) / std
    else:
        return img_rgb_u8.astype(np.float32) / 255.0


def resize_longest_side_and_pad(img_rgb: np.ndarray, target_h: int, target_w: int):
    h, w = img_rgb.shape[:2]
    scale = min(target_h / h, target_w / w)
    new_h, new_w = int(round(h * scale)), int(round(w * scale))
    new_h, new_w = min(new_h, target_h), min(new_w, target_w)
    
    resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_h, pad_w = target_h - new_h, target_w - new_w
    resized_padded = cv2.copyMakeBorder(resized, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return resized_padded, scale, (new_h, new_w), (pad_h, pad_w)


def unpad_and_resize_mask(mask_in: np.ndarray, orig_h: int, orig_w: int, new_hw, pad_hw):
    new_h, new_w = new_hw
    cropped = mask_in[:new_h, :new_w]
    return cv2.resize(cropped, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)


class MobileSAMTFLite:
    def __init__(self, models_dir: str, delegate=None):
        enc_path = os.path.join(models_dir, MOBILESAM_ENCODER)
        dec_path = os.path.join(models_dir, MOBILESAM_DECODER)
        
        self.encoder = LiteModel(enc_path, delegate=delegate)
        self.decoder = LiteModel(dec_path, delegate=delegate)

        print("[MobileSAM] Encoder inputs:", json.dumps(_summarize_io(self.encoder.inp), indent=2))
        print("[MobileSAM] Encoder outputs:", json.dumps(_summarize_io(self.encoder.out), indent=2))
        print("[MobileSAM] Decoder inputs:", json.dumps(_summarize_io(self.decoder.inp), indent=2))
        print("[MobileSAM] Decoder outputs:", json.dumps(_summarize_io(self.decoder.out), indent=2))

        enc_in0 = self.encoder.inp[0]
        self.enc_in_index = enc_in0["index"]
        self.enc_in_shape = list(enc_in0["shape"])
        self.enc_in_dtype = enc_in0["dtype"]

        if self.enc_in_shape[-1] == 3:
            self.enc_layout = "NHWC"
            self.enc_h, self.enc_w = int(self.enc_in_shape[1]), int(self.enc_in_shape[2])
        else:
            self.enc_layout = "NCHW"
            self.enc_h, self.enc_w = int(self.enc_in_shape[2]), int(self.enc_in_shape[3])

        self.dec_map = self._build_decoder_input_map()
        self._cache = {"frame_id": -1, "emb": None, "meta": None}

    def _build_decoder_input_map(self) -> Dict[str, int]:
        m = {}
        for d in self.decoder.inp:
            name = (d.get("name") or "").lower()
            shape = list(d.get("shape", []))
            idx = d["index"]
            
            if "embed" in name or (len(shape) == 4 and 256 in shape and 64 in shape):
                m["embedding"] = idx
            elif "point" in name and "coord" in name or (len(shape) == 3 and shape[-1] == 2):
                m["point_coords"] = idx
            elif "point" in name and "label" in name or (len(shape) == 2 and shape[0] == 1):
                m["point_labels"] = idx
            elif "mask_input" in name or (len(shape) == 4 and 256 in shape and 1 in shape and "embed" not in name):
                m["mask_input"] = idx
            elif "has_mask" in name or (len(shape) in (1, 2) and np.prod(shape) == 1):
                m["has_mask"] = idx
            elif "orig" in name or (len(shape) == 2 and shape[1] == 2 and "point" not in name):
                m["orig_size"] = idx
        return m

    def _encode(self, frame_bgr: np.ndarray):
        orig_h, orig_w = frame_bgr.shape[:2]
        img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized_padded, scale, new_hw, pad_hw = resize_longest_side_and_pad(img_rgb, self.enc_h, self.enc_w)

        if self.enc_in_dtype == np.uint8:
            x = resized_padded.astype(np.uint8)
        else:
            x = normalize_rgb_mobilesam(resized_padded).astype(np.float32)

        if self.enc_layout == "NHWC":
            x = x[None, ...]
        else:
            x = np.transpose(x, (2, 0, 1))[None, ...]

        t0 = time.time()
        outs = self.encoder.invoke_by_index({self.enc_in_index: x})
        enc_ms = (time.time() - t0) * 1000.0

        embedding = outs[0]
        meta = {
            "orig_h": orig_h, "orig_w": orig_w, "scale": float(scale),
            "new_hw": new_hw, "pad_hw": pad_hw,
            "enc_h": self.enc_h, "enc_w": self.enc_w, "enc_ms": float(enc_ms),
        }
        return embedding, meta

    def _prepare_points(self, points_xy, labels, meta):
        if len(points_xy) == 0:
            return np.zeros((1, 1, 2), dtype=np.float32), np.array([[-1]], dtype=np.float32)

        pts = []
        for (x, y) in points_xy:
            if POINTS_NORMALIZED:
                x0, y0 = x * meta["orig_w"], y * meta["orig_h"]
            else:
                x0, y0 = x, y
            x0 = max(0, min(x0, meta["orig_w"] - 1))
            y0 = max(0, min(y0, meta["orig_h"] - 1))
            pts.append((x0 * meta["scale"], y0 * meta["scale"]))

        return np.array(pts, dtype=np.float32)[None, ...], np.array(labels, dtype=np.float32)[None, ...]

    def _decode(self, embedding, meta, points_xy, labels):
        feed = {}

        # Embedding
        emb_idx = self.dec_map["embedding"]
        emb_det = next(d for d in self.decoder.inp if d["index"] == emb_idx)
        feed[emb_idx] = fit_tensor(embedding, list(emb_det["shape"])).astype(emb_det["dtype"])

        # Points
        if "point_coords" in self.dec_map and "point_labels" in self.dec_map:
            pts_idx, lbl_idx = self.dec_map["point_coords"], self.dec_map["point_labels"]
            pts_det = next(d for d in self.decoder.inp if d["index"] == pts_idx)
            lbl_det = next(d for d in self.decoder.inp if d["index"] == lbl_idx)

            pts, lbl = self._prepare_points(points_xy, labels, meta)
            exp_n = list(pts_det["shape"])[1]
            
            if pts.shape[1] < exp_n:
                pad_n = exp_n - pts.shape[1]
                pts = np.concatenate([pts, np.zeros((1, pad_n, 2), np.float32)], axis=1)
                lbl = np.concatenate([lbl, -np.ones((1, pad_n), np.float32)], axis=1)
            elif pts.shape[1] > exp_n:
                pts, lbl = pts[:, :exp_n, :], lbl[:, :exp_n]

            feed[pts_idx] = pts.astype(pts_det["dtype"])
            feed[lbl_idx] = lbl.astype(lbl_det["dtype"])

        # Mask input / has_mask
        if "mask_input" in self.dec_map:
            mi_det = next(d for d in self.decoder.inp if d["index"] == self.dec_map["mask_input"])
            feed[self.dec_map["mask_input"]] = np.zeros(mi_det["shape"], dtype=mi_det["dtype"])
        if "has_mask" in self.dec_map:
            hm_det = next(d for d in self.decoder.inp if d["index"] == self.dec_map["has_mask"])
            feed[self.dec_map["has_mask"]] = np.zeros(hm_det["shape"], dtype=hm_det["dtype"])

        # Orig size
        if "orig_size" in self.dec_map:
            os_det = next(d for d in self.decoder.inp if d["index"] == self.dec_map["orig_size"])
            if ORIG_SIZE_ORDER == "wh":
                orig = np.array([[meta["orig_w"], meta["orig_h"]]], dtype=np.float32)
            else:
                orig = np.array([[meta["orig_h"], meta["orig_w"]]], dtype=np.float32)
            feed[self.dec_map["orig_size"]] = orig.astype(os_det["dtype"])

        t0 = time.time()
        outs = self.decoder.invoke_by_index(feed)
        dec_ms = (time.time() - t0) * 1000.0

        masks = outs[0]
        m = np.squeeze(masks)
        if m.ndim == 3:
            m = m[0]
        
        if (m.shape[0], m.shape[1]) != (self.enc_h, self.enc_w):
            m = cv2.resize(m, (self.enc_w, self.enc_h), interpolation=cv2.INTER_LINEAR)

        m_orig = unpad_and_resize_mask(m, meta["orig_h"], meta["orig_w"], meta["new_hw"], meta["pad_hw"])
        
        # Auto threshold
        if m_orig.min() < -0.5 or m_orig.max() > 1.5:
            threshold = 0.0
        else:
            threshold = 0.5
        
        m_bin = (m_orig > threshold).astype(np.uint8)
        return m_bin, float(meta["enc_ms"]), float(dec_ms)

    def segment(self, frame_bgr: np.ndarray, frame_id: int, points_xy, labels):
        if self._cache["frame_id"] != frame_id or self._cache["emb"] is None:
            emb, meta = self._encode(frame_bgr)
            self._cache = {"frame_id": frame_id, "emb": emb, "meta": meta}
        else:
            emb, meta = self._cache["emb"], self._cache["meta"]

        mask, enc_ms, dec_ms = self._decode(emb, meta, points_xy, labels)
        return {"mask": mask, "enc_ms": enc_ms, "dec_ms": dec_ms, "meta": meta}


# -----------------------
# TrackAnything (簡化版)
# -----------------------
def normalize_rgb_track(img_rgb_u8: np.ndarray) -> np.ndarray:
    if TRACK_NORM == "imagenet":
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        return (img_rgb_u8.astype(np.float32) / 255.0 - mean) / std
    elif TRACK_NORM == "sam":
        mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
        return (img_rgb_u8.astype(np.float32) - mean) / std
    else:
        return img_rgb_u8.astype(np.float32) / 255.0


class MemoryBank:
    """Memory bank for TrackAnything - 完全對照官方 memory_util.py"""
    def __init__(self, ck: int, cv: int, h: int, w: int, max_frames: int = 3):
        self.ck = ck  # key channels (64)
        self.cv = cv  # value channels (512)
        self.h, self.w = h, w
        self.hw = h * w
        self.max_frames = max(1, max_frames)
        
        # 官方格式 (flatten 後)：
        # mk: (1, CK, N) - memory keys
        # ms: (1, 1, N)  - memory shrinkage  
        # mv: (num_obj, CV, N) - memory values
        # me: (1, CK, N) - memory selection (可選)
        self.mk = None
        self.ms = None
        self.mv = None
        self.me = None  # selection
        self.num_frames = 0

    def reset(self):
        self.mk = self.ms = self.mv = self.me = None
        self.num_frames = 0

    def add_frame(self, key, shrinkage, value, selection=None):
        """
        key: (1, 64, H, W) - NCHW
        shrinkage: (1, 1, H, W) - NCHW
        value: (1, 1, 512, H, W) - 5D -> 需要轉成 (1, 512, HW)
        selection: (1, 64, H, W) - NCHW (可選)
        """
        # Key: (1, 64, H, W) -> (1, 64, HW)
        k = key.reshape(1, self.ck, -1)
        
        # Shrinkage: (1, 1, H, W) -> (1, 1, HW)
        s = shrinkage.reshape(1, 1, -1)
        
        # Value: (1, 1, 512, H, W) -> (1, 512, HW)
        v = value
        while v.ndim > 4:
            v = v.squeeze(0) if v.shape[0] == 1 else v.squeeze(1)
        # 現在 v 是 (1, 512, H, W) 或 (512, H, W)
        if v.ndim == 3:
            v = v[np.newaxis, ...]
        v = v.reshape(1, self.cv, -1)  # (1, 512, HW)
        
        # Selection: (1, 64, H, W) -> (1, 64, HW)
        e = None
        if selection is not None:
            e = selection.reshape(1, self.ck, -1)

        if DEBUG_TRACK:
            print(f"[Memory] add_frame:")
            print(f"  k: {k.shape}, range=[{k.min():.3f}, {k.max():.3f}]")
            print(f"  s: {s.shape}, range=[{s.min():.3f}, {s.max():.3f}]")
            print(f"  v: {v.shape}, range=[{v.min():.3f}, {v.max():.3f}]")
            if e is not None:
                print(f"  e: {e.shape}, range=[{e.min():.3f}, {e.max():.3f}]")

        if self.mk is None:
            self.mk = k.astype(np.float32)
            self.ms = s.astype(np.float32)
            self.mv = v.astype(np.float32)
            self.me = e.astype(np.float32) if e is not None else None
            self.num_frames = 1
        else:
            self.mk = np.concatenate([self.mk, k], axis=2)
            self.ms = np.concatenate([self.ms, s], axis=2)
            self.mv = np.concatenate([self.mv, v], axis=2)
            if e is not None and self.me is not None:
                self.me = np.concatenate([self.me, e], axis=2)
            self.num_frames += 1

        # Limit memory size
        while self.num_frames > self.max_frames:
            self.mk = self.mk[:, :, self.hw:]
            self.ms = self.ms[:, :, self.hw:]
            self.mv = self.mv[:, :, self.hw:]
            if self.me is not None:
                self.me = self.me[:, :, self.hw:]
            self.num_frames -= 1

    def _get_similarity(self, mk, ms, qk, qe):
        """
        完全對照官方 memory_util.py 的 get_similarity
        
        mk: (1, CK, N) - memory keys
        ms: (1, 1, N)  - memory shrinkage
        qk: (1, CK, HW) - query keys
        qe: (1, CK, HW) - query selection (可選)
        
        Returns: (1, N, HW) - similarity
        """
        CK = mk.shape[1]
        
        # ms: (1, 1, N) -> (1, N, 1) for broadcasting
        ms_t = ms.transpose(0, 2, 1) if ms is not None else None  # (1, N, 1)
        
        if qe is not None:
            # 有 selection 時：計算負 L2 距離
            # mk: (1, CK, N) -> mk_t: (1, N, CK)
            mk_t = mk.transpose(0, 2, 1)  # (1, N, CK)
            
            # a_sq = mk_t @ qe = (1, N, CK) @ (1, CK, HW) = (1, N, HW)
            # 但這裡是 mk^2 @ qe
            a_sq = np.matmul(mk_t ** 2, qe)  # (1, N, HW)
            
            # two_ab = 2 * mk_t @ (qk * qe)
            two_ab = 2 * np.matmul(mk_t, qk * qe)  # (1, N, HW)
            
            # b_sq = sum(qe * qk^2, axis=1, keepdims=True)
            b_sq = np.sum(qe * (qk ** 2), axis=1, keepdims=True)  # (1, 1, HW)
            
            similarity = -a_sq + two_ab - b_sq  # (1, N, HW)
        else:
            # 沒有 selection 時：簡化的 L2 距離
            # a_sq = sum(mk^2, axis=1, keepdims=True) -> (1, 1, N) -> (1, N, 1)
            a_sq = np.sum(mk ** 2, axis=1, keepdims=True).transpose(0, 2, 1)  # (1, N, 1)
            
            # two_ab = 2 * mk_t @ qk = (1, N, CK) @ (1, CK, HW) = (1, N, HW)
            mk_t = mk.transpose(0, 2, 1)
            two_ab = 2 * np.matmul(mk_t, qk)  # (1, N, HW)
            
            similarity = -a_sq + two_ab  # (1, N, HW)
        
        # Apply shrinkage and scale
        if ms_t is not None:
            similarity = similarity * ms_t / math.sqrt(CK)
        else:
            similarity = similarity / math.sqrt(CK)
        
        return similarity

    def _do_softmax(self, similarity):
        """
        對照官方 memory_util.py 的 do_softmax
        
        similarity: (1, N, HW)
        Returns: (1, N, HW) - affinity (softmax over N dimension)
        """
        # softmax over dim=1 (N dimension)
        sim_max = np.max(similarity, axis=1, keepdims=True)
        exp_sim = np.exp(similarity - sim_max)
        affinity = exp_sim / (np.sum(exp_sim, axis=1, keepdims=True) + 1e-9)
        return affinity

    def match_memory(self, query_key, query_selection=None):
        """
        對照官方 memory_manager.py 的 match_memory
        
        query_key: (1, 64, H, W) - NCHW
        query_selection: (1, 64, H, W) - NCHW (可選)
        
        Returns: (1, 1, 512, H, W) - 5D tensor (memory readout)
        """
        # Flatten query key: (1, 64, H, W) -> (1, 64, HW)
        qk = query_key.reshape(1, self.ck, -1)
        
        # Flatten query selection if provided
        qe = None
        if query_selection is not None:
            qe = query_selection.reshape(1, self.ck, -1)
        
        if DEBUG_TRACK:
            print(f"[Memory] match_memory:")
            print(f"  qk: {qk.shape}, range=[{qk.min():.3f}, {qk.max():.3f}]")
            print(f"  mk: {self.mk.shape}, range=[{self.mk.min():.3f}, {self.mk.max():.3f}]")
            print(f"  ms: {self.ms.shape}, range=[{self.ms.min():.3f}, {self.ms.max():.3f}]")
            if qe is not None:
                print(f"  qe: {qe.shape}, range=[{qe.min():.3f}, {qe.max():.3f}]")
        
        # Get similarity
        similarity = self._get_similarity(self.mk, self.ms, qk, qe)
        
        if DEBUG_TRACK:
            print(f"  similarity: {similarity.shape}, range=[{similarity.min():.3f}, {similarity.max():.3f}]")
        
        # Softmax to get affinity
        affinity = self._do_softmax(similarity)  # (1, N, HW)
        
        if DEBUG_TRACK:
            print(f"  affinity: sum={affinity.sum(axis=1).mean():.4f}, max={affinity.max():.4f}")
        
        # Readout: mv @ affinity
        # mv: (1, CV, N), affinity: (1, N, HW) -> (1, CV, HW)
        readout = np.matmul(self.mv, affinity)  # (1, 512, HW)
        
        if DEBUG_TRACK:
            print(f"  readout: {readout.shape}, range=[{readout.min():.3f}, {readout.max():.3f}]")
        
        # Reshape to 5D: (1, 1, 512, H, W)
        readout = readout.reshape(1, 1, self.cv, self.h, self.w).astype(np.float32)
        
        return readout


class TrackAnythingTFLite:
    def __init__(self, models_dir: str, delegate=None):
        self.mem = None
        
        key_path = os.path.join(models_dir, TA_KEY_SHRINK)
        val_path = os.path.join(models_dir, TA_VALUE)
        seg_path = os.path.join(models_dir, TA_SEGMENT)
        noshrink_path = os.path.join(models_dir, TA_KEY_NOSHRINK)

        self.key_shrink = LiteModel(key_path, delegate=delegate)
        self.val = LiteModel(val_path, delegate=delegate)
        self.seg = LiteModel(seg_path, delegate=delegate)
        self.key_noshrink = LiteModel(noshrink_path, delegate=delegate) if os.path.exists(noshrink_path) else None

        # 印出所有模型的 IO 資訊
        # print("[Track] KeyShrink inputs:", json.dumps(_summarize_io(self.key_shrink.inp), indent=2))
        # print("[Track] KeyShrink outputs:", json.dumps(_summarize_io(self.key_shrink.out), indent=2))
        # print("[Track] Value inputs:", json.dumps(_summarize_io(self.val.inp), indent=2))
        # print("[Track] Value outputs:", json.dumps(_summarize_io(self.val.out), indent=2))
        # print("[Track] Segment inputs:", json.dumps(_summarize_io(self.seg.inp), indent=2))
        # print("[Track] Segment outputs:", json.dumps(_summarize_io(self.seg.out), indent=2))
        
        if self.key_noshrink:
            pass
            # print("[Track] KeyNoShrink inputs:", json.dumps(_summarize_io(self.key_noshrink.inp), indent=2))
            # print("[Track] KeyNoShrink outputs:", json.dumps(_summarize_io(self.key_noshrink.out), indent=2))

        # 偵測模型輸入尺寸
        in0 = self.key_shrink.inp[0]
        shp = list(in0["shape"])
        if shp[-1] == 3:
            self.img_layout, self.model_h, self.model_w = "NHWC", int(shp[1]), int(shp[2])
        else:
            self.img_layout, self.model_h, self.model_w = "NCHW", int(shp[2]), int(shp[3])
        
        # 計算各 scale 的尺寸
        self.h16, self.w16 = self.model_h // 16, self.model_w // 16
        self.h8, self.w8 = self.model_h // 8, self.model_w // 8
        self.h4, self.w4 = self.model_h // 4, self.model_w // 4
        
        print(f"[Track] Model Input: {self.model_w}x{self.model_h}, Layout: {self.img_layout}")
        print(f"[Track] Feature sizes: f16={self.h16}x{self.w16}, f8={self.h8}x{self.w8}, f4={self.h4}x{self.w4}")
        
        self.reset()

    def reset(self):
        self.hidden = None
        if self.mem:
            self.mem.reset()
        self.mem = None
        self.tracking = False
        self.frame_count = 0
        self.last_mask = None

    def preprocess_image(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Preprocess image: resize, normalize, convert to model input format"""
        t0 = time.time()
        if frame_bgr.shape[0] != self.model_h or frame_bgr.shape[1] != self.model_w:
            frame = cv2.resize(frame_bgr, (self.model_w, self.model_h), interpolation=cv2.INTER_LINEAR)
        else:
            frame = frame_bgr
        
        # BGR -> RGB, normalize with ImageNet stats
        x = normalize_rgb_track(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        if self.img_layout == "NHWC":
            out = x[None, ...].astype(np.float32)
        else:
            out = np.transpose(x, (2, 0, 1))[None, ...].astype(np.float32)
            
        dt = time.time() - t0
        # 只在比較慢的時候印出來，或者每幀印一次
        if dt > 0.01: # > 10ms
            print(f"[PERF] Preprocess: {dt*1000:.1f} ms", flush=True)
            
        return out

    def encode_key_with_shrinkage(self, img):
        """
        輸出：key (1,64,H/16,W/16), shrinkage (1,1,H/16,W/16), selection (1,64,H/16,W/16), f16 (1,1024,H/16,W/16)
        """
        idx = self.key_shrink.inp[0]["index"]
        outs = self.key_shrink.invoke_by_index({idx: img})
        
        if DEBUG_TRACK:
            print(f"[Track] KeyShrink outputs: {[o.shape for o in outs]}")
        
        # 根據 shape 辨識輸出
        key = shrinkage = selection = f16 = None
        key_candidates = []
        
        for o in outs:
            o_4d = to_nchw(o)
            if o_4d.ndim != 4:
                continue
            ch = o_4d.shape[1]
            
            if ch == 1:
                shrinkage = o_4d
            elif ch == 64:
                key_candidates.append(o_4d)
            elif ch == 1024:
                f16 = o_4d
        
        # key 和 selection 都是 64ch，按順序取
        if len(key_candidates) >= 2:
            key = key_candidates[0]
            selection = key_candidates[1]
        elif len(key_candidates) == 1:
            key = key_candidates[0]
            selection = key_candidates[0].copy()
        
        return key, shrinkage, selection, f16

    def encode_key_without_shrinkage(self, img):
        """
        輸出：key, selection, f16, f8, f4
        官方格式：
          key: (1, 64, H/16, W/16)
          selection: (1, 64, H/16, W/16)
          f16: (1, 1024, H/16, W/16)
          f8: (1, 512, H/8, W/8)
          f4: (1, 256, H/4, W/4)
        """
        if self.key_noshrink is None:
            return None, None, None, None, None
        
        idx = self.key_noshrink.inp[0]["index"]
        outs = self.key_noshrink.invoke_by_index({idx: img})
        
        if DEBUG_TRACK:
            print(f"[Track] KeyNoShrink outputs: {[o.shape for o in outs]}")
        
        key = selection = f16 = f8 = f4 = None
        key_candidates = []
        
        for o in outs:
            o_4d = to_nchw(o)
            if o_4d.ndim != 4:
                continue
            ch = o_4d.shape[1]
            h = o_4d.shape[2]
            
            if ch == 64 and h == self.h16:
                key_candidates.append(o_4d)
            elif ch == 1024 and h == self.h16:
                f16 = o_4d
            elif ch == 512 and h == self.h8:
                f8 = o_4d
            elif ch == 256 and h == self.h4:
                f4 = o_4d
        
        if len(key_candidates) >= 2:
            key = key_candidates[0]
            selection = key_candidates[1]
        elif len(key_candidates) == 1:
            key = key_candidates[0]
            selection = key_candidates[0].copy()
        
        if DEBUG_TRACK:
            print(f"[Track] Parsed NoShrink - key: {key.shape if key is not None else None}, f16: {f16.shape if f16 is not None else None}, f8: {f8.shape if f8 is not None else None}, f4: {f4.shape if f4 is not None else None}")
        
        return key, selection, f16, f8, f4

    def encode_value(self, img, mask, f16, hidden):
        """
        官方輸入格式：
          image: (1, 3, H, W) 或 (1, H, W, 3)
          mask: (1, H, W) - 注意是 3D!
          f16: (1, 1024, H/16, W/16)
          hidden_state: (1, 1, 64, H/16, W/16) - 5D!
        
        官方輸出格式：
          prob: (2, H, W)
          value: (1, 1, 512, H/16, W/16) - 5D!
          hidden: (1, 1, 64, H/16, W/16) - 5D!
        """
        # 準備 hidden state - 必須是 5D
        if hidden is None:
            hidden_5d = np.zeros((1, 1, 64, self.h16, self.w16), dtype=np.float32)
        else:
            hidden_5d = hidden
            if hidden_5d.ndim == 4:
                hidden_5d = hidden_5d[:, np.newaxis, :, :, :]
        
        # 準備 mask - 應該是 3D (1, H, W)
        mask_3d = mask
        while mask_3d.ndim > 3:
            mask_3d = mask_3d.squeeze()
        if mask_3d.ndim == 2:
            mask_3d = mask_3d[np.newaxis, ...]
        
        # ====== 診斷：檢查 mask 是否有值 ======
        # print(f"[Track] encode_value inputs:")
        # print(f"  img: shape={img.shape}, range=[{img.min():.3f}, {img.max():.3f}]")
        # print(f"  mask_3d: shape={mask_3d.shape}, sum={mask_3d.sum():.0f}, range=[{mask_3d.min():.3f}, {mask_3d.max():.3f}]")
        # print(f"  f16: shape={f16.shape}")
        # print(f"  hidden_5d: shape={hidden_5d.shape}")
        
        # 建立 feed dict
        feed = {}
        feed_info = {}
        
        for inp in self.val.inp:
            idx = inp["index"]
            shape = tuple(inp["shape"])
            dtype = inp["dtype"]
            
            matched_name = "ZEROS"
            tensor_to_use = None
            
            # Image: 4D tensor with 3 channels (NCHW or NHWC)
            if len(shape) == 4 and (shape[1] == 3 or shape[-1] == 3):
                matched_name = "image"
                tensor_to_use = img
            # Mask: 3D tensor (1, H, W)
            elif len(shape) == 3:
                matched_name = "mask"
                tensor_to_use = mask_3d
            # F16: 4D tensor with 1024 channels
            elif len(shape) == 4 and (shape[1] == 1024 or shape[-1] == 1024):
                matched_name = "f16"
                tensor_to_use = f16
            # Hidden 5D: (1, 1, 64, H, W)
            elif len(shape) == 5 and shape[2] == 64:
                matched_name = "hidden_5D"
                tensor_to_use = hidden_5d
            # Hidden 4D: (1, 64, H, W)
            elif len(shape) == 4 and (shape[1] == 64 or shape[-1] == 64):
                matched_name = "hidden_4D"
                h_4d = hidden_5d[:, 0, :, :, :] if hidden_5d.ndim == 5 else hidden_5d
                tensor_to_use = h_4d
            
            if tensor_to_use is not None:
                fitted = fit_tensor(tensor_to_use, list(shape))
                feed[idx] = fitted.astype(dtype)
                feed_info[idx] = f"{matched_name}: {tensor_to_use.shape} -> {fitted.shape}"
            else:
                feed[idx] = np.zeros(shape, dtype=dtype)
                feed_info[idx] = f"ZEROS (expected {shape})"
        
        # print(f"[Track] Value encoder feed:")
        # for idx, info in feed_info.items():
        #     print(f"  input[{idx}]: {info}")
        
        outs = self.val.invoke_by_index(feed)
        
        # print(f"[Track] Value encoder outputs:")
        # for i, o in enumerate(outs):
        #     print(f"  output[{i}]: shape={o.shape}, range=[{o.min():.4f}, {o.max():.4f}]")
        
        # 解析輸出
        prob = value = hidden_out = None
        
        for o in outs:
            shape = o.shape
            
            # prob: (2, H, W) 或類似
            if len(shape) == 3 and shape[0] == 2:
                prob = o
            elif len(shape) == 4 and shape[1] == 2:
                prob = o[0]
            # value: 包含 512
            elif 512 in shape:
                value = o
                if value.ndim == 4:
                    value = value[:, np.newaxis, :, :, :]
            # hidden: 包含 64 (但不是 512)
            elif 64 in shape and 512 not in shape:
                hidden_out = o
                if hidden_out.ndim == 4:
                    hidden_out = hidden_out[:, np.newaxis, :, :, :]
        
        # print(f"[Track] Value parsed:")
        # if prob is not None:
        #     print(f"  prob: shape={prob.shape}, range=[{prob.min():.4f}, {prob.max():.4f}]")
        # if value is not None:
        #     print(f"  value: shape={value.shape}, range=[{value.min():.4f}, {value.max():.4f}]")
        # if hidden_out is not None:
        #     print(f"  hidden: shape={hidden_out.shape}, range=[{hidden_out.min():.4f}, {hidden_out.max():.4f}]")
        
        return prob, value, hidden_out

    def segment(self, f16, f8, f4, memory_readout, hidden):
        # 印出所有輸入的統計
        # 印出所有輸入的統計
        # print(f"[Track] === Segment Inputs ===")
        # if f16 is not None:
        #     print(f"  f16: shape={f16.shape}, range=[{f16.min():.3f}, {f16.max():.3f}]")
        # if f8 is not None:
        #     print(f"  f8: shape={f8.shape}, range=[{f8.min():.3f}, {f8.max():.3f}]")
        # if f4 is not None:
        #     print(f"  f4: shape={f4.shape}, range=[{f4.min():.3f}, {f4.max():.3f}]")
        # if memory_readout is not None:
        #     print(f"  memory_readout: shape={memory_readout.shape}, range=[{memory_readout.min():.3f}, {memory_readout.max():.3f}]")
        # if hidden is not None:
        #     print(f"  hidden: shape={hidden.shape}, range=[{hidden.min():.3f}, {hidden.max():.3f}]")
        
        # 準備 hidden - 必須是 5D
        if hidden is None:
            hidden_5d = np.zeros((1, 1, 64, self.h16, self.w16), dtype=np.float32)
        else:
            hidden_5d = hidden
            if hidden_5d.ndim == 4:
                hidden_5d = hidden_5d[:, np.newaxis, :, :, :]
        
        # 建立 feed dict
        feed = {}
        feed_info = {}
        
        for inp in self.seg.inp:
            idx = inp["index"]
            shape = tuple(inp["shape"])
            dtype = inp["dtype"]
            
            matched_name = "ZEROS"
            tensor_to_use = None
            
            # 根據 shape 匹配輸入
            if len(shape) == 4 and shape[1] == 1024 and shape[2] == self.h16:
                matched_name = "f16"
                tensor_to_use = f16
            elif len(shape) == 4 and shape[1] == 512 and shape[2] == self.h8:
                matched_name = "f8"
                tensor_to_use = f8
            elif len(shape) == 4 and shape[1] == 256 and shape[2] == self.h4:
                matched_name = "f4"
                tensor_to_use = f4
            elif len(shape) == 5 and shape[2] == 512:
                matched_name = "memory_readout_5D"
                tensor_to_use = memory_readout
            elif len(shape) == 5 and shape[2] == 64:
                matched_name = "hidden_5D"
                tensor_to_use = hidden_5d
            elif len(shape) == 4 and shape[1] == 512 and shape[2] == self.h16:
                matched_name = "memory_readout_4D"
                tensor_to_use = memory_readout[:, 0] if memory_readout.ndim == 5 else memory_readout
            elif len(shape) == 4 and shape[1] == 64 and shape[2] == self.h16:
                matched_name = "hidden_4D"
                tensor_to_use = hidden_5d[:, 0] if hidden_5d.ndim == 5 else hidden_5d
            
            if tensor_to_use is not None:
                fitted = fit_tensor(tensor_to_use, list(shape))
                feed[idx] = fitted.astype(dtype)
                feed_info[idx] = f"{matched_name}: {tensor_to_use.shape} -> {fitted.shape}"
            else:
                feed[idx] = np.zeros(shape, dtype=dtype)
                feed_info[idx] = f"ZEROS (expected {shape})"
        
        # print(f"[Track] === Segment Feed ===")
        # for idx, info in feed_info.items():
        #     print(f"  input[{idx}]: {info}")
        
        outs = self.seg.invoke_by_index(feed)
        
        # print(f"[Track] === Segment Outputs ===")
        # for i, o in enumerate(outs):
        #     print(f"  output[{i}]: shape={o.shape}, range=[{o.min():.4f}, {o.max():.4f}]")
        
        # 解析輸出
        prob = hidden_out = None
        
        for o in outs:
            shape = o.shape
            
            if len(shape) == 3 and shape[0] == 2:
                prob = o
            elif len(shape) == 4 and shape[1] == 2:
                prob = o[0]
            elif 64 in shape and (len(shape) < 3 or shape[0] != 2):
                hidden_out = o
                if hidden_out.ndim == 4:
                    hidden_out = hidden_out[:, np.newaxis, :, :, :]
        
        return prob, hidden_out

    def _prob_to_mask(self, prob: np.ndarray) -> np.ndarray:
        """
        將 prob (2, H, W) 轉換為 binary mask
        channel 0 = background, channel 1 = foreground
        """
        if prob is None:
            print("[Track] WARNING: prob is None!")
            return np.zeros((self.model_h, self.model_w), dtype=np.uint8)
        
        # 詳細診斷 - 每幀都印
        # 詳細診斷 - 每幀都印
        # print(f"[Track] prob shape: {prob.shape}, dtype: {prob.dtype}")
        # print(f"[Track] prob range: min={prob.min():.4f}, max={prob.max():.4f}, mean={prob.mean():.4f}")
        
        if prob.ndim == 3 and prob.shape[0] == 2:
            bg = prob[0]
            fg = prob[1]
            # print(f"[Track] bg range: min={bg.min():.4f}, max={bg.max():.4f}")
            # print(f"[Track] fg range: min={fg.min():.4f}, max={fg.max():.4f}")
            
            # 檢查是否需要 softmax (如果數值太大)
            if prob.max() > 50 or prob.min() < -50:
                # print("[Track] Values too large, applying softmax...")
                exp_prob = np.exp(prob - np.max(prob, axis=0, keepdims=True))
                prob = exp_prob / (np.sum(exp_prob, axis=0, keepdims=True) + 1e-9)
                bg, fg = prob[0], prob[1]
                # print(f"[Track] After softmax - fg range: min={fg.min():.4f}, max={fg.max():.4f}")
            
            mask = (fg > bg).astype(np.uint8)
            # mask_pct = 100.0 * mask.sum() / mask.size
            # print(f"[Track] Mask: {mask.sum()} pixels ({mask_pct:.1f}%)")
            
        elif prob.ndim == 3 and prob.shape[0] == 1:
            val = prob[0]
            # print(f"[Track] Single channel range: min={val.min():.4f}, max={val.max():.4f}")
            
            if val.min() < -1 or val.max() > 2:
                # Logit -> sigmoid
                val = 1.0 / (1.0 + np.exp(-np.clip(val, -20, 20)))
                # print(f"[Track] After sigmoid: min={val.min():.4f}, max={val.max():.4f}")
            
            mask = (val > 0.5).astype(np.uint8)
            # print(f"[Track] Mask: {mask.sum()} pixels ({100.0*mask.sum()/mask.size:.1f}%)")
        else:
            # print(f"[Track] Unexpected shape: {prob.shape}")
            mask = (prob > 0.5).astype(np.uint8)
            if mask.ndim > 2:
                mask = mask.squeeze()
        
        return mask

    def init_from_mask(self, frame_bgr: np.ndarray, init_mask_u8: np.ndarray):
        # print(f"[Track] ==================== INIT ====================")
        # print(f"[Track] Frame: {frame_bgr.shape}, Mask pixels: {init_mask_u8.sum()}")
        
        if init_mask_u8.sum() == 0:
            print("[Track] ERROR: Empty mask!")
            return
        
        img = self.preprocess_image(frame_bgr)
        # print(f"[Track] Preprocessed: shape={img.shape}, range=[{img.min():.3f}, {img.max():.3f}]")
        
        mask = cv2.resize(init_mask_u8, (self.model_w, self.model_h), interpolation=cv2.INTER_NEAREST)
        mask = mask.astype(np.float32)
        # print(f"[Track] Resized mask: {mask.shape}, pixels={mask.sum():.0f}")
        
        # Encode key
        key, shrinkage, selection, f16 = self.encode_key_with_shrinkage(img)
        # print(f"[Track] Key: {key.shape}, range=[{key.min():.3f}, {key.max():.3f}]")
        # print(f"[Track] Shrinkage: {shrinkage.shape}, range=[{shrinkage.min():.3f}, {shrinkage.max():.3f}]")
        # print(f"[Track] F16: {f16.shape}, range=[{f16.min():.3f}, {f16.max():.3f}]")
        
        # Encode value
        prob, value, hidden = self.encode_value(img, mask, f16, None)
        # print(f"[Track] Value: {value.shape if value is not None else None}")
        # if value is not None:
        #     print(f"[Track] Value range: [{value.min():.3f}, {value.max():.3f}]")
        # print(f"[Track] Hidden: {hidden.shape if hidden is not None else None}")
        
        # 建立 Memory Bank
        self.mem = MemoryBank(64, 512, self.h16, self.w16, MEM_MAX_FRAMES)
        self.mem.add_frame(key, shrinkage, value, selection)  # <-- 加入 selection
        
        # print(f"[Track] Memory created:")
        # print(f"  mk: {self.mem.mk.shape}, range=[{self.mem.mk.min():.3f}, {self.mem.mk.max():.3f}]")
        # print(f"  ms: {self.mem.ms.shape}, range=[{self.mem.ms.min():.3f}, {self.mem.ms.max():.3f}]")
        # print(f"  mv: {self.mem.mv.shape}, range=[{self.mem.mv.min():.3f}, {self.mem.mv.max():.3f}]")
        
        self.hidden = hidden
        self.tracking = True
        self.frame_count = 1
        
        # print(f"[Track] ==================== INIT DONE ====================")

    def step(self, frame_bgr: np.ndarray):
        """處理一幀並回傳 mask"""
        if not self.tracking or self.mem is None:
            return None
        
        img = self.preprocess_image(frame_bgr)
        
        # Encode key without shrinkage
        key, selection, f16, f8, f4 = self.encode_key_without_shrinkage(img)
        
        # Memory matching
        # 再次檢查 mem，因為這是一個耗時操作前的檢查
        if self.mem is None:
            return None
        
        t_match = time.time()
        memory_readout = self.mem.match_memory(key, selection)
        dt_match = (time.time() - t_match) * 1000
        
        if self.frame_count % 30 == 0:
            print(f"[PERF] MemMatch: {dt_match:.1f} ms", flush=True)
        
        # ===== 新增診斷：比較 memory_readout 和原始 mv =====
        # if self.frame_count <= 3:
        #     mv_direct = self.mem.mv.reshape(1, 1, 512, self.h16, self.w16)
        #     print(f"[Track] DEBUG frame {self.frame_count}:")
        #     print(f"  mv_direct: [{mv_direct.min():.3f}, {mv_direct.max():.3f}]")
        #     print(f"  memory_readout: [{memory_readout.min():.3f}, {memory_readout.max():.3f}]")
        #     diff = np.abs(mv_direct - memory_readout).max()
        #     print(f"  max diff: {diff:.6f}")
        # ===== 診斷結束 =====
        
        # Segment
        prob, hidden = self.segment(f16, f8, f4, memory_readout, self.hidden)
        self.hidden = hidden
        
        # Convert to mask
        mask = self._prob_to_mask(prob)
        self.last_mask = mask
        self.frame_count += 1
        
        # Resize to original frame size
        fh, fw = frame_bgr.shape[:2]
        return cv2.resize(mask, (fw, fh), interpolation=cv2.INTER_NEAREST)


# -----------------------
# Web App
# -----------------------
@dataclass
class PromptState:
    points_xy: List[Tuple[float, float]]
    labels: List[int]
    lock: threading.Lock = None
    def __post_init__(self):
        if self.lock is None:
            self.lock = threading.Lock()


CAPTURE_PIPELINE = (
    "v4l2src device={device} ! "
    "image/jpeg,width={width},height={height},framerate={fps}/1 ! "
    "jpegdec ! videoconvert ! video/x-raw,format=BGR ! "
    "appsink name=appsink emit-signals=true max-buffers=1 drop=true sync=false"
)


class SamTrackWebApp:
    def __init__(self, device: str, width: int, height: int, fps: int, mobilesam_dir: str, track_dir: str, use_qnn: bool = True):
        self.device = device
        self.width = width
        self.height = height
        self.fps = fps

        self.prompt = PromptState(points_xy=[], labels=[])
        self.last_frame_bgr = None
        self.last_overlay_bgr = None
        self.last_frame_lock = threading.Lock()
        self.frame_id = 0
        self.running = True
        self.frame_q = queue.Queue(maxsize=1)
        self.pending_init = None

        self.stats_lock = threading.Lock()
        self.stats = {
            "mobilesam": {"enc_ms": None, "dec_ms": None, "err": None, "ts": None},
            "track": {"frames": 0, "err": None, "ts": None},
        }

        delegate = None
        if use_qnn:
            print("[INIT] Loading QNN delegate...")
            delegate = load_qnn_delegate()

        print("[INIT] Loading MobileSAM...")
        self.msam = MobileSAMTFLite(mobilesam_dir, delegate=delegate)

        print("[INIT] Loading TrackAnything...")
        self.ta = TrackAnythingTFLite(track_dir, delegate=delegate)

        self.capture_pipeline = None
        self.mainloop = None

    def start_capture(self):
        pipeline_str = CAPTURE_PIPELINE.format(device=self.device, width=self.width, height=self.height, fps=self.fps)
        print(f"[CAPTURE] {pipeline_str}")
        self.capture_pipeline = Gst.parse_launch(pipeline_str)
        appsink = self.capture_pipeline.get_by_name("appsink")
        appsink.connect("new-sample", self._on_sample)
        self.capture_pipeline.set_state(Gst.State.PLAYING)

        self.mainloop = GLib.MainLoop()
        threading.Thread(target=self.mainloop.run, daemon=True).start()

    def _on_sample(self, sink):
        sample = sink.emit("pull-sample")
        buf = sample.get_buffer()
        caps = sample.get_caps()
        s = caps.get_structure(0)
        w, h = s.get_value("width"), s.get_value("height")
        ok, mapinfo = buf.map(Gst.MapFlags.READ)
        if ok:
            frame = np.frombuffer(mapinfo.data, np.uint8).reshape((h, w, 3)).copy()
            buf.unmap(mapinfo)

            with self.last_frame_lock:
                self.last_frame_bgr = frame
                self.frame_id += 1
                fid = self.frame_id

            try:
                if self.frame_q.full():
                    self.frame_q.get_nowait()
                self.frame_q.put_nowait((fid, frame))
            except Exception:
                pass

        return Gst.FlowReturn.OK

    def _overlay_mask(self, frame_bgr: np.ndarray, mask_u8: np.ndarray, color=(0, 0, 255)) -> np.ndarray:
        if mask_u8 is None or mask_u8.sum() == 0:
            return frame_bgr
        overlay = frame_bgr.copy()
        overlay[mask_u8 == 1] = color
        return cv2.addWeighted(frame_bgr, 1.0 - OVERLAY_ALPHA, overlay, OVERLAY_ALPHA, 0)

    def inference_loop(self):
        while self.running:
            try:
                fid, frame = self.frame_q.get(timeout=0.5)
            except queue.Empty:
                continue

            pending = None
            with self.stats_lock:
                pending = self.pending_init

            ov = frame

            if pending is not None:
                pfid, pframe, pmask = pending
                
                # 顯示 SAM mask (綠色)
                if pmask is not None and pmask.sum() > 0:
                    disp_mask = cv2.resize(pmask, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
                    ov = self._overlay_mask(frame, disp_mask, color=(0, 255, 0))

                with self.stats_lock:
                    self.pending_init = None
                    
                try:
                    t0 = time.time()
                    self.ta.reset()
                    self.ta.init_from_mask(pframe, pmask)
                    dt = time.time() - t0
                    print(f"[PERF] Track Init: {dt*1000:.1f} ms", flush=True)
                    
                    with self.stats_lock:
                        self.stats["track"].update({"frames": self.ta.frame_count, "err": None, "ts": time.time()})
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    print(f"[ERROR] Track Init Failed: {e}", flush=True)
                    with self.stats_lock:
                        self.stats["track"].update({"err": str(e), "ts": time.time()})

            try:
                if self.ta.tracking:
                    t0 = time.time()
                    mask = self.ta.step(frame)
                    dt = time.time() - t0
                    # 每 30 幀印一次追蹤時間，避免洗版
                    if self.ta.frame_count % 30 == 0:
                         print(f"[PERF] Track Step: {dt*1000:.1f} ms", flush=True)
                    
                    if mask is not None and mask.sum() > 0:
                        ov = self._overlay_mask(frame, mask, color=(0, 0, 255))

                with self.last_frame_lock:
                    self.last_overlay_bgr = ov

                with self.stats_lock:
                    self.stats["track"].update({"frames": int(self.ta.frame_count), "ts": time.time()})
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"[ERROR] Track Step Failed: {e}")
                with self.last_frame_lock:
                    self.last_overlay_bgr = frame
                with self.stats_lock:
                    self.stats["track"].update({"err": str(e), "ts": time.time()})

    def mobilesam_segment_on_latest_frame(self, points_xy, labels):
        with self.last_frame_lock:
            frame = None if self.last_frame_bgr is None else self.last_frame_bgr.copy()
            fid = self.frame_id

        if frame is None:
            raise RuntimeError("No frame yet")

        t0 = time.time()
        out = self.msam.segment(frame, fid, points_xy, labels)
        dt = time.time() - t0
        
        print(f"[PERF] MobileSAM Total: {dt*1000:.1f} ms (Enc: {out['enc_ms']:.1f}, Dec: {out['dec_ms']:.1f})", flush=True)
        
        mask = out["mask"]
        with self.stats_lock:
            self.stats["mobilesam"].update({"enc_ms": out["enc_ms"], "dec_ms": out["dec_ms"], "err": None, "ts": time.time()})
            self.pending_init = (fid, frame, mask)

        return fid, mask, out["enc_ms"], out["dec_ms"]

    def reset_all(self):
        with self.prompt.lock:
            self.prompt.points_xy = []
            self.prompt.labels = []
        self.ta.reset()
        with self.stats_lock:
            self.pending_init = None
            self.stats["mobilesam"].update({"err": None})
            self.stats["track"].update({"err": None, "frames": 0})

    def start_http(self, host: str, port: int):
        app = Flask(__name__)

        PAGE_HTML = f"""
<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>MobileSAM + TrackAnything</title>
  <style>
    body {{ font-family: sans-serif; margin: 16px; }}
    .row {{ display: flex; gap: 16px; align-items: flex-start; }}
    .panel {{ border: 1px solid #ccc; padding: 12px; border-radius: 10px; }}
    #wrap {{ position: relative; display: inline-block; }}
    #cam {{ display: block; }}
    #overlay {{ position: absolute; left: 0; top: 0; pointer-events: none; }}
    button {{ margin-right: 8px; }}
    .hint {{ color: #444; font-size: 13px; margin-top: 8px; }}
    .stat {{ font-family: monospace; white-space: pre; font-size: 12px; }}
  </style>
</head>
<body>
  <h2>MobileSAM + TrackAnything</h2>
  <div class="row">
    <div class="panel">
      <div id="wrap">
        <img id="cam" src="/mjpeg" width="{self.width}" height="{self.height}"/>
        <canvas id="overlay" width="{self.width}" height="{self.height}"></canvas>
      </div>
      <div class="hint">Click to add point (Shift+Click for negative)</div>
      <div style="margin-top: 10px;">
        <button onclick="clearPoints()">Clear points</button>
        <button onclick="resetAll()">Reset tracking</button>
      </div>
      <div class="stat" id="stat"></div>
    </div>
    <div class="panel" style="min-width: 300px;">
      <h3>Points</h3>
      <div class="stat" id="pts"></div>
    </div>
  </div>
<script>
const cam = document.getElementById('cam');
const canvas = document.getElementById('overlay');
const ctx = canvas.getContext('2d');
let points = [];

function drawPoints() {{
  ctx.clearRect(0,0,canvas.width,canvas.height);
  for (const p of points) {{
    ctx.beginPath();
    ctx.arc(p.x, p.y, 5, 0, Math.PI*2);
    ctx.fillStyle = (p.label===1) ? 'lime' : 'yellow';
    ctx.fill();
    ctx.strokeStyle = 'black';
    ctx.lineWidth = 2;
    ctx.stroke();
  }}
}}

function refreshUI() {{
  document.getElementById('pts').textContent = JSON.stringify(points, null, 2);
  drawPoints();
}}

cam.addEventListener('click', async (ev) => {{
  const rect = cam.getBoundingClientRect();
  const x = (ev.clientX - rect.left) * (canvas.width / rect.width);
  const y = (ev.clientY - rect.top) * (canvas.height / rect.height);
  const label = ev.shiftKey ? 0 : 1;
  points.push({{x: Math.round(x), y: Math.round(y), label}});
  refreshUI();
  await fetch('/prompt', {{
    method: 'POST',
    headers: {{'Content-Type':'application/json'}},
    body: JSON.stringify({{points: points.map(p => [p.x, p.y]), labels: points.map(p => p.label)}})
  }});
}});

async function clearPoints() {{
  points = [];
  refreshUI();
  await fetch('/clear_points', {{method:'POST'}});
}}

async function resetAll() {{
  points = [];
  refreshUI();
  await fetch('/reset', {{method:'POST'}});
}}

async function updateStatus() {{
  const r = await fetch('/status');
  const j = await r.json();
  document.getElementById('stat').textContent = JSON.stringify(j, null, 2);
}}

setInterval(updateStatus, 1000);
refreshUI();
</script>
</body>
</html>
"""

        @app.after_request
        def cors(r):
            r.headers["Access-Control-Allow-Origin"] = "*"
            r.headers["Access-Control-Allow-Headers"] = "Content-Type"
            r.headers["Access-Control-Allow-Methods"] = "GET,POST,OPTIONS"
            return r

        @app.get("/")
        def index():
            return PAGE_HTML

        @app.get("/status")
        def status():
            with self.stats_lock:
                s = json.loads(json.dumps(self.stats))
            return jsonify({"stats": s, "tracking": self.ta.tracking, "frames": self.ta.frame_count})

        @app.post("/clear_points")
        def clear_points():
            with self.prompt.lock:
                self.prompt.points_xy = []
                self.prompt.labels = []
            return jsonify({"ok": True})

        @app.post("/reset")
        def reset():
            self.reset_all()
            return jsonify({"ok": True})

        @app.post("/prompt")
        def prompt():
            data = request.get_json(force=True)
            pts = data.get("points", [])
            lbs = data.get("labels", [])

            with self.last_frame_lock:
                if self.last_frame_bgr is not None:
                    real_h, real_w = self.last_frame_bgr.shape[:2]
                else:
                    real_h, real_w = self.height, self.width

            pts2 = [(float(p[0]), float(p[1])) for p in pts]
            lbs2 = [int(v) for v in lbs] if lbs else [1] * len(pts2)
            
            print(f"[DEBUG] Received prompt: {len(pts2)} points", flush=True)

            with self.prompt.lock:
                self.prompt.points_xy = pts2
                self.prompt.labels = lbs2

            try:
                fid, mask, enc_ms, dec_ms = self.mobilesam_segment_on_latest_frame(pts2, lbs2)
                return jsonify({"ok": True, "frame_id": fid, "mask_sum": int(mask.sum())})
            except Exception as e:
                return jsonify({"ok": False, "error": str(e)}), 500

        @app.get("/mjpeg")
        def mjpeg():
            def gen():
                while True:
                    with self.last_frame_lock:
                        frame = self.last_overlay_bgr if self.last_overlay_bgr is not None else self.last_frame_bgr
                    if frame is None:
                        time.sleep(0.05)
                        continue
                    jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                    time.sleep(1.0 / max(1, self.fps))
            return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

        print(f"[HTTP] http://{host}:{port}/")
        app.run(host=host, port=port, threaded=True)

    def run(self, http_host: str, http_port: int):
        self.start_capture()
        threading.Thread(target=self.inference_loop, daemon=True).start()
        self.start_http(http_host, http_port)


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--device", default=DEFAULT_DEVICE)
    p.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    p.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    p.add_argument("--fps", type=int, default=DEFAULT_FPS)
    p.add_argument("--mobilesam-dir", default=DEFAULT_MOBILESAM_DIR)
    p.add_argument("--track-dir", default=DEFAULT_TRACK_DIR)
    p.add_argument("--http-host", default=DEFAULT_HTTP_HOST)
    p.add_argument("--http-port", type=int, default=DEFAULT_HTTP_PORT)
    p.add_argument("--no-qnn", action="store_true")
    args = p.parse_args()

    Gst.init(None)
    app = SamTrackWebApp(
        device=args.device, width=args.width, height=args.height, fps=args.fps,
        mobilesam_dir=args.mobilesam_dir, track_dir=args.track_dir, use_qnn=(not args.no_qnn),
    )
    app.run(args.http_host, args.http_port)

if __name__ == "__main__":
    main()