#!/usr/bin/env python3
"""
Offline pre-merger & exact Hadamard-256 ConvRot INT8 quantizer for MiniMax-H3 + Lakonik/pi-H3 1.5.

Why pre-merge offline?
  1. Eliminates runtime LoRA loading / merging overhead completely.
  2. Applies the exact orthogonal Hadamard-256 (H4 x H4 x H4 x H4) input-channel rotation matching
     stable-diffusion.cpp's `convrot_kernel.h` to < 1e-6 error, smoothing activation outliers so
     per-channel INT8 (`int8_tensorwise` + `convrot_groupsize=256`) runs at full CUTLASS TensorCore
     speed with near-BF16 visual fidelity.
  3. Correctly handles the Diffusers `[value, gate]` -> MiniMax-H3 `[gate, value]` half-swap on
     `ff.net.0.proj` (`mlp.fc1`) matching `stable-diffusion.cpp/src/model/adapter/lora.hpp`.

Supports BOTH:
  - Official HuggingFace Diffusers sharded checkpoints (e.g. `MiniMaxAI/MiniMax-H3`, `transformer/` subfolder)
  - Single-file original-format BF16/FP16 or INT8 checkpoints (e.g. `blocks.*` naming)

Examples:
  # Official MiniMaxAI/MiniMax-H3 (Diffusers sharded BF16) + Lakonik/pi-H3 1.5 2-step adapter:
  python3 scripts/merge_pih3_convrot.py \
      --base-repo MiniMaxAI/MiniMax-H3 --base-subfolder transformer \
      --adapter-repo Lakonik/pi-H3 \
      --adapter-file pi_h3_1_5_2step_adapter/diffusion_pytorch_model.safetensors \
      --out minimax_h3_pih3_1.5_2step_int8_convrot.safetensors

  # Local single-file original-format checkpoint + local adapter:
  python3 scripts/merge_pih3_convrot.py \
      --base-path ./minimax_h3_bf16.safetensors \
      --adapter-path ./diffusion_pytorch_model.safetensors \
      --out minimax_h3_pih3_1.5_2step_int8_convrot.safetensors
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def map_diffusers_key(name: str) -> str:
    """Map Diffusers MiniMax-H3 tensor names to canonical sd.cpp `blocks.*` layout."""
    for p in ("model.diffusion_model.", "diffusion_model.", "transformer."):
        if name.startswith(p):
            name = name[len(p):]
            break

    prefix_map = [
        ("transformer_blocks.", "blocks."),
        ("token_refiner.refiner_blocks.", "token_refiner.blocks."),
        ("norm_out.norm.", "final_layer.norm."),
        ("norm_out.linear.", "final_layer.adaln_proj.linear."),
        ("proj_out.", "final_layer.video_out."),
        ("audio_proj_out.", "final_layer.audio_out."),
    ]
    for old, new in prefix_map:
        if name.startswith(old):
            name = new + name[len(old):]
            break

    name_map = [
        (".attn.to_out.0.", ".attn.out_proj."),
        (".ff.net.0.proj.", ".mlp.fc1."),
        (".ff.net.2.", ".mlp.fc2."),
    ]
    for old, new in name_map:
        name = name.replace(old, new)
    return name


def swap_glu_halves(t: torch.Tensor) -> torch.Tensor:
    """Swap [value, gate] <-> [gate, value] along output dimension 0."""
    half = t.shape[0] // 2
    assert t.shape[0] == half * 2, f"Expected even dim 0 for GLU swap, got {t.shape}"
    return torch.cat([t[half:], t[:half]], dim=0).contiguous()


def build_h256(device: torch.device) -> torch.Tensor:
    """Exact normalized orthogonal Hadamard-256 matching sd.cpp `convrot_kernel.h`."""
    h4 = 0.5 * torch.tensor(
        [
            [1, 1, 1, -1],
            [1, 1, -1, 1],
            [1, -1, 1, 1],
            [-1, 1, 1, 1],
        ],
        dtype=torch.float32,
        device=device,
    )
    h16 = torch.kron(h4, h4)
    h256 = torch.kron(h16, h16).contiguous()
    err = (h256 @ h256.T - torch.eye(256, device=device)).abs().max().item()
    assert err < 1e-6, f"H256 orthogonality check failed: max_err={err}"
    return h256


def load_base_checkpoint(
    base_path: str | None,
    base_repo: str | None,
    base_file: str | None,
    base_subfolder: str | None,
    cache_dir: str | None,
) -> tuple[dict[str, torch.Tensor], bool]:
    """Load single or sharded safetensors base checkpoint. Returns (state_dict, is_diffusers_layout)."""
    files: list[Path] = []
    if base_path:
        p = Path(base_path)
        if p.is_dir():
            idx = p / "diffusion_pytorch_model.safetensors.index.json"
            if idx.exists():
                wm = json.loads(idx.read_text(encoding="utf-8"))["weight_map"]
                files = [p / f for f in sorted(set(wm.values()))]
            else:
                files = sorted(p.glob("*.safetensors"))
        else:
            files = [p]
    elif base_repo:
        from huggingface_hub import hf_hub_download, snapshot_download

        if base_file:
            files = [Path(hf_hub_download(base_repo, base_file, subfolder=base_subfolder, cache_dir=cache_dir))]
        else:
            allow = [f"{base_subfolder}/*.safetensors", f"{base_subfolder}/*.json"] if base_subfolder else ["*.safetensors", "*.json"]
            snap = Path(snapshot_download(base_repo, allow_patterns=allow, cache_dir=cache_dir))
            sub = snap / base_subfolder if base_subfolder else snap
            idx = sub / "diffusion_pytorch_model.safetensors.index.json"
            if idx.exists():
                wm = json.loads(idx.read_text(encoding="utf-8"))["weight_map"]
                files = [sub / f for f in sorted(set(wm.values()))]
            else:
                files = sorted(sub.glob("*.safetensors"))
    else:
        raise ValueError("Provide either --base-path or --base-repo.")

    if not files:
        raise FileNotFoundError("No .safetensors files found for base checkpoint.")

    raw: dict[str, torch.Tensor] = {}
    for fp in files:
        with safe_open(str(fp), framework="pt", device="cpu") as f:
            for k in f.keys():
                raw[k] = f.get_tensor(k)

    is_diffusers = any(k.startswith("transformer_blocks.") or ".ff.net.0.proj." in k for k in raw)
    if not is_diffusers:
        return raw, False

    # Normalize Diffusers base checkpoint into canonical sd.cpp `blocks.*` format:
    # - fuse to_q/to_k/to_v -> qkv_proj
    # - swap [value, gate] -> [gate, value] on ff.net.0.proj -> mlp.fc1
    canonical: dict[str, torch.Tensor] = {}
    qkv_parts: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in raw.items():
        if ".attn.to_q." in k or ".attn.to_k." in k or ".attn.to_v." in k:
            for tag in ("to_q", "to_k", "to_v"):
                needle = f".attn.{tag}."
                if needle in k:
                    prefix, suffix = k.split(needle, 1)
                    ck = map_diffusers_key(prefix + ".attn.qkv_proj." + suffix)
                    qkv_parts.setdefault(ck, {})[tag] = v
                    break
            continue

        ck = map_diffusers_key(k)
        if ".ff.net.0.proj." in k and (k.endswith(".weight") or k.endswith(".bias")):
            v = swap_glu_halves(v)
        canonical[ck] = v

    for ck, parts in qkv_parts.items():
        if set(parts.keys()) == {"to_q", "to_k", "to_v"}:
            canonical[ck] = torch.cat([parts["to_q"], parts["to_k"], parts["to_v"]], dim=0).contiguous()
        else:
            raise RuntimeError(f"Incomplete QKV parts for {ck}: {sorted(parts.keys())}")

    return canonical, True


def should_quantize_convrot(mod: str, w: torch.Tensor) -> bool:
    """Quantize large 2D linear weights inside transformer blocks (K divisible by 256)."""
    if w.ndim != 2:
        return False
    n_out, k_in = w.shape
    if k_in < 256 or (k_in % 256) != 0 or n_out < 256:
        return False
    if not (mod.startswith("blocks.") or mod.startswith("token_refiner.blocks.")):
        return False
    # Keep tiny modulation/final projections in BF16 for exact conditioning dynamics
    if ".adaln_proj." in mod or mod.startswith("final_layer."):
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-merge MiniMax-H3 + pi-H3 adapter and quantize to INT8 ConvRot-256.")
    parser.add_argument("--base-path", help="Local path to base safetensors file or directory.")
    parser.add_argument("--base-repo", help="HuggingFace repo ID for base model (e.g. MiniMaxAI/MiniMax-H3).")
    parser.add_argument("--base-file", help="Specific safetensors filename inside --base-repo (optional).")
    parser.add_argument("--base-subfolder", default=None, help="Subfolder inside --base-repo (e.g. transformer).")
    parser.add_argument("--adapter-path", help="Local path to pi-H3 adapter safetensors.")
    parser.add_argument("--adapter-repo", default="Lakonik/pi-H3", help="HuggingFace repo ID for pi-H3 adapter.")
    parser.add_argument(
        "--adapter-file",
        default="pi_h3_1_5_2step_adapter/diffusion_pytorch_model.safetensors",
        help="Adapter file inside --adapter-repo.",
    )
    parser.add_argument("--cache-dir", default=None, help="Optional HuggingFace download cache dir.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Compute device.")
    parser.add_argument("--no-glu-swap", action="store_true", help="Disable Diffusers [value,gate]->[gate,value] swap on ff.net.0.proj LoRA.")
    parser.add_argument("--out", required=True, help="Output merged INT8 ConvRot-256 safetensors path.")
    args = parser.parse_args()

    device = torch.device(args.device)
    t0 = time.monotonic()

    print("[1/4] Loading base checkpoint...", flush=True)
    base, base_was_diffusers = load_base_checkpoint(
        args.base_path, args.base_repo, args.base_file, args.base_subfolder, args.cache_dir
    )
    print(f"      Loaded {len(base)} tensors (diffusers_layout={base_was_diffusers}) in {time.monotonic() - t0:.1f}s", flush=True)

    print("[2/4] Loading pi-H3 adapter...", flush=True)
    if args.adapter_path:
        ad_path = args.adapter_path
    else:
        from huggingface_hub import hf_hub_download

        ad_path = hf_hub_download(args.adapter_repo, args.adapter_file, cache_dir=args.cache_dir)
    ad = load_file(ad_path, device="cpu")

    overrides: dict[str, torch.Tensor] = {}
    lora_a: dict[str, torch.Tensor] = {}
    lora_b: dict[str, torch.Tensor] = {}
    lora_scale: dict[str, float] = {}
    swapped_count = 0

    for raw_k, v in ad.items():
        mk = map_diffusers_key(raw_k)
        if mk.endswith(".lora_A.weight"):
            lora_a[mk[: -len(".lora_A.weight")]] = v
        elif mk.endswith(".lora_B.weight"):
            mod = mk[: -len(".lora_B.weight")]
            # Diffusers SwiGLU stores [value, gate]; MiniMax-H3 uses [gate, value] (sd.cpp lora.hpp:132).
            if not args.no_glu_swap and ".ff.net.0.proj." in raw_k:
                v = swap_glu_halves(v)
                swapped_count += 1
            lora_b[mod] = v
        elif mk.endswith(".alpha"):
            lora_scale[mk[: -len(".alpha")]] = float(v.item())
        else:
            if not args.no_glu_swap and ".ff.net.0.proj." in raw_k and (raw_k.endswith(".weight") or raw_k.endswith(".bias")):
                v = swap_glu_halves(v)
            overrides[mk] = v

    assert set(lora_a.keys()) == set(lora_b.keys()), "Mismatched lora_A / lora_B keys in adapter!"
    print(
        f"      Adapter parsed: {len(overrides)} overrides + {len(lora_a)} LoRA pairs "
        f"(GLU-swapped {swapped_count} fc1 lora_B tensors)",
        flush=True,
    )

    print(f"[3/4] Merging & Hadamard-256 ConvRot INT8 quantizing on {device}...", flush=True)
    t2 = time.monotonic()
    h256 = build_h256(device)
    cq_bytes = json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}).encode("utf-8")
    cq_tensor = torch.tensor(list(cq_bytes), dtype=torch.uint8)

    i8_base_modules = {k[: -len(".weight")] for k, v in base.items() if k.endswith(".weight") and v.dtype == torch.int8}
    merged: dict[str, torch.Tensor] = {}
    quant_meta_layers: dict[str, dict[str, Any]] = {}
    handled_overrides: set[str] = set()
    handled_loras: set[str] = set()

    with torch.no_grad():
        for k in sorted(base.keys()):
            if k.endswith(".comfy_quant") or k.endswith(".weight_scale"):
                mod = k.rsplit(".", 1)[0]
                if mod in i8_base_modules:
                    continue

            if k.endswith(".weight"):
                mod = k[: -len(".weight")]
                if k in overrides:
                    merged[k] = overrides[k].to(torch.bfloat16).contiguous()
                    handled_overrides.add(k)
                    continue

                is_base_i8 = mod in i8_base_modules
                has_lora = mod in lora_a
                want_quant = is_base_i8 or should_quantize_convrot(mod, base[k])

                if is_base_i8 or has_lora or want_quant:
                    if is_base_i8:
                        w_i8 = base[k].to(device=device, dtype=torch.float32)
                        ws = base[mod + ".weight_scale"].to(device=device, dtype=torch.float32)
                        if ws.ndim == 1:
                            ws = ws.unsqueeze(1)
                        w = w_i8 * ws
                    else:
                        w = base[k].to(device=device, dtype=torch.float32)

                    if has_lora:
                        la = lora_a[mod].to(device=device, dtype=torch.float32)
                        lb = lora_b[mod].to(device=device, dtype=torch.float32)
                        rank = la.shape[0]
                        scale_f = (lora_scale[mod] / rank) if mod in lora_scale else 1.0
                        w = w + scale_f * (lb @ la)
                        handled_loras.add(mod)

                    if want_quant and w.ndim == 2 and w.shape[1] >= 256 and (w.shape[1] % 256) == 0:
                        n_out, k_in = w.shape
                        w_rot = (w.view(n_out, k_in // 256, 256) @ h256).view(n_out, k_in)
                        scale = w_rot.abs().amax(dim=1).clamp_min(1e-8) / 127.0
                        q = (w_rot / scale.unsqueeze(1)).round().clamp(-127.0, 127.0).to(torch.int8)
                        merged[k] = q.cpu().contiguous()
                        merged[mod + ".weight_scale"] = scale.to(torch.float32).cpu().contiguous()
                        merged[mod + ".comfy_quant"] = cq_tensor.clone()
                        quant_meta_layers[mod] = {
                            "format": "int8_tensorwise",
                            "convrot": True,
                            "convrot_groupsize": 256,
                            "orig_dtype": "torch.bfloat16",
                        }
                    else:
                        merged[k] = w.to(torch.bfloat16).cpu().contiguous()
                    del w
                    continue

            if k in overrides:
                merged[k] = overrides[k].to(base[k].dtype).contiguous()
                handled_overrides.add(k)
            else:
                merged[k] = base[k]

        for k, v in overrides.items():
            if k not in handled_overrides:
                merged[k] = v.contiguous()
                handled_overrides.add(k)

    missing_ov = set(overrides.keys()) - handled_overrides
    missing_lo = set(lora_a.keys()) - handled_loras
    assert not missing_ov, f"Unmatched adapter overrides: {sorted(missing_ov)[:10]}"
    assert not missing_lo, f"Unmatched adapter LoRAs: {sorted(missing_lo)[:10]}"

    print(
        f"      Done in {time.monotonic() - t2:.1f}s: {len(quant_meta_layers)} ConvRot-256 INT8 layers, "
        f"{len(handled_loras)} LoRAs merged, {len(handled_overrides)} overrides applied.",
        flush=True,
    )

    print(f"[4/4] Saving {args.out}...", flush=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t3 = time.monotonic()
    save_file(
        merged,
        str(out_path),
        metadata={"_quantization_metadata": json.dumps({"format_version": "1.0", "layers": quant_meta_layers})},
    )
    size_gb = out_path.stat().st_size / (1024**3)
    print(f"[OK] Saved {out_path} ({size_gb:.2f} GiB) in {time.monotonic() - t3:.1f}s", flush=True)


if __name__ == "__main__":
    main()
