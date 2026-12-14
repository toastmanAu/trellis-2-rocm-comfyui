# TRELLIS 2 + ComfyUI on AMD ROCm — End-to-End Install Guide

A working install of [microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2) (image-to-3D, 4B parameter model) inside ComfyUI on AMD GPUs via ROCm. Tested end-to-end with both **shape-only** and **full textured** pipelines on a 7900 XTX (gfx1100, 24 GB VRAM).

This guide consolidates fixes for several real bugs in the upstream wrapper that prevent the stack from working out-of-the-box on most environments. If you've tried the [Aero-Ex/ComfyUI-Trellis2-GGUF](https://github.com/Aero-Ex/ComfyUI-Trellis2-GGUF) install or the [egore/comfyui-trellis2-gguf-rocm](https://github.com/egore/comfyui-trellis2-gguf-rocm) ROCm fork and got stuck, this is the path that worked.

> **🖼️ See it running:** Live demo of meshes generated with this setup is at [`/docs`](./docs) (will be hosted via GitHub Pages once a few showpieces are added).

---

## What you'll have at the end

- ComfyUI running on ROCm with **45 TRELLIS-2 nodes** registered
- 6 native HIP extensions built and loadable: `cumesh`, `flex_gemm`, `nvdiffrast`, `nvdiffrec_render`, `o_voxel`, `custom_rasterizer`
- TRELLIS auto-downloads its model weights (~2.5 GB GGUF Q4 / ~8 GB BF16) from `Aero-Ex/Trellis2-GGUF` into `ComfyUI/models/Trellis2/`
- Working image-to-3D pipeline producing `.glb` outputs from your reference images

---

## Prerequisites

| | Tested | Notes |
|---|---|---|
| **GPU** | AMD Radeon RX 7900 XTX (gfx1100) | Should also work on 7900 XT, 7800 XT, 7700 XT (same Navi 31/32 ISA). 7600/7600 XT = gfx1102 — change the arch flag below. **RDNA4 (gfx1201) confirmed working** by a contributor — see [RDNA4 notes](#rdna4--gfx1201) below. RDNA2 (6000-series) untested; would need ROCm 6.x and may hit Triton kernel issues |
| **OS** | Ubuntu 22.04 (kernel 6.8) | Other Linux distros should work; ROCm packages must match |
| **ROCm** | 7.2.2 | 7.0+ likely fine; 6.x untested with this stack |
| **Python** | 3.10.12 | The wrapper authors test on 3.14; 3.10 works with the patches in this repo |
| **Disk** | ~15 GB free | Build temp ~2 GB, downloads ~3 GB GGUF or ~8 GB BF16, build artifacts in site-packages |
| **VRAM** | 8 GB+ workable, 16 GB+ comfortable | Q4_K_M model + low_vram=True fits in 8 GB; BF16 + textured pipeline wants 16+ |

**Confirm your GPU's ISA target before starting:**

```bash
rocminfo | grep "Name:.*gfx" | head -1
# Example output:    Name:                    gfx1100
```

Use whatever your card reports (`gfx1100`, `gfx1101`, `gfx1102`, `gfx1201`) anywhere this guide says `gfx1100`.

The patches default to `gfx1100`. **If your card differs, don't edit the patch** — skip `01-gfx-arch.patch` and run this instead, which rewrites every occurrence in one pass:

```bash
sed -i 's/gfx1102/gfx1101/g' install-trellis2-gguf-rocm.sh   # your target here
```

---

## Step 1 — Install ROCm-enabled PyTorch and ComfyUI

If you already have ComfyUI on ROCm, skip to Step 2.

```bash
# ROCm 7.2 PyTorch wheels (adjust URL for your ROCm version)
pip install --user torch torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/rocm7.2

# Verify ROCm + GPU detected
python3 -c "import torch; print('torch:', torch.__version__); \
  print('hip:', torch.version.hip); \
  print('cuda_avail:', torch.cuda.is_available()); \
  print('device:', torch.cuda.get_device_name(0))"
# Expect: torch 2.11.0+rocm7.2, hip 7.2.x, cuda_avail True, device Radeon RX 7900 XTX

# ComfyUI
git clone https://github.com/comfyanonymous/ComfyUI.git ~/ComfyUI
cd ~/ComfyUI
pip install --user -r requirements.txt
```

Test ComfyUI loads cleanly before going further:

```bash
cd ~/ComfyUI
python3 main.py --listen 0.0.0.0 --port 8188
# Browse to http://localhost:8188 — should show the empty canvas. Ctrl-C to stop.
```

---

## Step 2 — Clone the egore ROCm wrapper

```bash
cd ~/ComfyUI/custom_nodes
git clone https://github.com/egore/comfyui-trellis2-gguf-rocm.git
cd comfyui-trellis2-gguf-rocm
git checkout 0afa00c9   # pinned: the commit this guide's patches are generated against
```

> **Why pin?** The patches in Step 3 are generated against `0afa00c9` (current `main` as of writing — the repo hasn't moved since 2026-04-22). Pinning means `git apply` can't fail on you if upstream shifts. To try a newer commit, drop the `git checkout` and expect to resolve patch offsets by hand.

ComfyUI imports every directory under `custom_nodes/`, including this script-only directory. Drop a no-op `__init__.py` to prevent a startup error:

```bash
cat > __init__.py <<'EOF'
# This directory is the install script (not a custom node).
NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
EOF
```

---

## Step 3 — Apply the install-script patches

The egore install script has four issues outside its tester's exact environment, plus one security issue. Apply patches `01` through `04` and `07` from this repo (`05` and `06` are for the node itself, later).

> **Patches regenerated 2026-09-16.** The original hand-written patches failed to apply against *any* published upstream commit ([#1](https://github.com/toastmanAu/trellis-2-rocm-comfyui/issues/1)) — trailing whitespace had been stripped, which silently broke the hunk line accounting. All patches are now machine-generated with `git diff` and verified to apply cleanly, in sequence, to a fresh clone at the pinned commit.

```bash
# Clone this guide repo somewhere (or copy just the patches/ dir)
cd /tmp
git clone https://github.com/toastmanAu/trellis-2-rocm-comfyui.git
cd ~/ComfyUI/custom_nodes/comfyui-trellis2-gguf-rocm

# Apply each patch
git apply /tmp/trellis-2-rocm-comfyui/patches/01-gfx-arch.patch
git apply /tmp/trellis-2-rocm-comfyui/patches/02-comfy-root-home.patch
git apply /tmp/trellis-2-rocm-comfyui/patches/03-pip-user-flag.patch
git apply /tmp/trellis-2-rocm-comfyui/patches/04-site-packages-user.patch
git apply /tmp/trellis-2-rocm-comfyui/patches/07-private-build-dir.patch
```

> **Don't have your GPU on `gfx1100`?** Skip `01-gfx-arch.patch` entirely and run the `sed` one-liner from [Prerequisites](#prerequisites) instead — `gfx1101` (Navi 32), `gfx1102` (Navi 33 / 7600-series), or `gfx1201` (RDNA4). Apply `02`–`04` and `07` as normal.

What each patch does:

| Patch | What it fixes |
|---|---|
| `01-gfx-arch.patch` | The script hardcodes `gfx1102` (the maintainer's 7600 XT). Change to your card's ISA. |
| `02-comfy-root-home.patch` | Repoints `COMFY_ROOT` from the script's directory to `$HOME` so `${COMFY_ROOT}/ComfyUI` resolves to a vanilla `~/ComfyUI` install. |
| `03-pip-user-flag.patch` | Adds `--user` to pip args so packages install to `~/.local/lib/python3.x/site-packages` instead of needing sudo. |
| `04-site-packages-user.patch` | Makes `SITE_PACKAGES` point at the user site-packages (matching the `--user` install) so post-install file patches target the right path. Without this the script dies at `curl: (23) Failure writing output` partway through. |
| `07-private-build-dir.patch` | **Security.** The script cloned CuMesh, FlexGEMM, TRELLIS.2 and nvdiffrast into the fixed shared path `/tmp/trellis2-rocm-build`, pip-installed from it and `rm -rf`'d it at the end. Another local user could pre-create that directory and get their code installed into your ComfyUI env, or plant a symlink for the final `rm -rf`. Now a private `mktemp -d` directory (mode 0700), removed on exit. |

---

## Step 4 — Run the install

Make sure ComfyUI is **not** running on port 8188 (the script checks and aborts if it is):

```bash
# If you have a systemd unit for ComfyUI:
systemctl --user stop comfyui.service
# Or just kill the process:
pkill -f "ComfyUI/main.py"
```

Then:

```bash
cd ~/ComfyUI/custom_nodes/comfyui-trellis2-gguf-rocm
bash ./install-trellis2-gguf-rocm.sh
```

This runs ~20–30 minutes the first time:

1. Downloads DINOv3 model (~1.2 GB)
2. Builds **CuMesh** from source with HIP patches (~5 min)
3. Builds **FlexGEMM** (Triton-based, ~1 min)
4. Builds **nvdiffrast** with HIP patches and OpenGL backend (~3 min)
5. Builds **nvdiffrec_render** (~2 min)
6. Builds **o_voxel** (~3 min)
7. Clones `Aero-Ex/ComfyUI-Trellis2-GGUF` into `custom_nodes/`
8. Installs Python requirements (transformers 5.2.0, sdnq, meshlib, pymeshlab, rembg, etc.)

---

## Step 5 — Apply the node-pack fixes

Two live upstream bugs in `Aero-Ex/ComfyUI-Trellis2-GGUF`, neither ROCm-specific — they affect CUDA users identically. Apply **after** Step 4 (the wrapper's source has to exist first):

```bash
cd ~/ComfyUI/custom_nodes/ComfyUI-Trellis2-GGUF
git apply /tmp/trellis-2-rocm-comfyui/patches/05-model-manager-bf16.patch
git apply /tmp/trellis-2-rocm-comfyui/patches/06-postprocess-infinite-vertices.patch
```

| Patch | What it fixes |
|---|---|
| `05-model-manager-bf16.patch` | `ensure_model_files()` appends `_bf16.safetensors` to a basename that already ends in `_bf16`, producing `_bf16_bf16.safetensors` → 404 on HuggingFace. Only affects the `Safetensors (BF16)` model_format pick; skippable if you only use GGUF quants. |
| `06-postprocess-infinite-vertices.patch` | `PostProcess Mesh` with `remove_infinite_vertices: true` crashes with `NameError: name 'remove_mesh_infinite_vertices' is not defined`. The real function is `MeshUtils.remove_infinite_vertices`; it must be class-qualified because the node's own boolean input of the same name shadows it in local scope. ([#3](https://github.com/toastmanAu/trellis-2-rocm-comfyui/issues/3), thanks [@Irongate3D](https://github.com/Irongate3D)) |

Both are generated against `Aero-Ex/ComfyUI-Trellis2-GGUF@b3b9e951` and verified to apply to a fresh clone.

---

## Step 6 — Build `custom_rasterizer` for ROCm

The egore script doesn't include `custom_rasterizer` (used by TRELLIS's texturing pipeline), but it lives inside the Hunyuan3D wrapper's tree and PyTorch's `CUDAExtension` auto-HIPifies the source. ~3-min build:

```bash
# Get the source (this is also the Hy3D wrapper, useful in its own right)
cd ~/ComfyUI/custom_nodes
git clone https://github.com/kijai/ComfyUI-Hunyuan3DWrapper.git
cd ComfyUI-Hunyuan3DWrapper/hy3dgen/texgen/custom_rasterizer

PYTORCH_ROCM_ARCH=gfx1100 \
  ROCM_HOME=/opt/rocm \
  HIP_HOME=/opt/rocm \
  CUDA_HOME=/opt/rocm \
  FORCE_CUDA=1 \
  python3 -m pip install --user --no-build-isolation .

# Verify
python3 -c "import custom_rasterizer; print(custom_rasterizer.__file__)"
```

---

## Step 7 — Launch ComfyUI with the right flag

TRELLIS uses `nvdiffrast`'s **OpenGL** backend on AMD (the CUDA rasterizer doesn't have a HIP port). OpenGL doesn't compose with ComfyUI's default xformers attention path, so you must pass `--use-pytorch-cross-attention`:

```bash
cd ~/ComfyUI
python3 main.py --listen 0.0.0.0 --port 8188 --use-pytorch-cross-attention
```

If you have a systemd user unit, add the flag to your `ExecStart`:

```ini
ExecStart=/usr/bin/python3 main.py --listen 0.0.0.0 --port 8188 --use-pytorch-cross-attention
```

```bash
systemctl --user daemon-reload && systemctl --user start comfyui.service
```

Watch for these markers in the log to confirm everything loaded:

```
[Trellis2] Using native ComfyUI-GGUF support (ops/dequant/loader)
0.7 seconds: /home/.../custom_nodes/ComfyUI-Trellis2-GGUF
```

If you see `IMPORT FAILED` for `comfyui-trellis2-gguf-rocm`, you forgot the no-op `__init__.py` from Step 2.

---

## Step 8 — Run a test workflow

ComfyUI ships example workflows in `~/ComfyUI/custom_nodes/ComfyUI-Trellis2-GGUF/example_workflows/`. Pick `LowPoly.json` for fastest first test.

> ⚠️ **Heads up:** Aero-Ex's example JSONs were authored against an older node schema; loading them in the current ComfyUI UI causes widget-position drift errors like `device: 'True' not in ['cpu', 'cuda']` or `model_format: 'flash_attn' not in [...]`. The values are correct but in the wrong dropdown slots.
>
> - **Manual fix:** re-pick `model_format`, `backend`, `device`, `low_vram` in the `Trellis2LoadModel_GGUF` node; re-pick `dual_contouring_resolution` in `Trellis2Remesh_GGUF`; re-pick `uv_unwrap_method` in `Trellis2MeshTexturing_GGUF`. The error messages name the offending fields.
> - **Or build fresh** from the Add Node menu — the registered node signatures are correct, only the example JSONs are stale.

Steps:

1. Browser → `http://localhost:8188`
2. Drag `LowPoly.json` onto the canvas
3. In `Trellis2LoadModel_GGUF`, set:
   - `modelname`: `TRELLIS.2-4B`
   - `model_format`: `GGUF Q4_K_M` (smallest first download)
   - `backend`: `sdpa` (only ROCm-compatible option — `flash_attn`, `xformers`, `flash_attn_3` are CUDA-only)
   - `device`: `cuda` *(yes, "cuda" — PyTorch ROCm advertises itself as CUDA via HIP)*
   - `low_vram`: `True`
   - `keep_models_loaded`: `True`
4. In `Trellis2LoadImageWithTransparency_GGUF`, upload a clear-subject reference image
5. **Critical:** in `Trellis2PreProcessImage_GGUF`, set `remove_background: True` if your image is RGB (no alpha). Set `False` only if you've pre-cut a transparent PNG yourself.
6. Queue Prompt

First run downloads ~2.5 GB of weights from `Aero-Ex/Trellis2-GGUF` to `~/ComfyUI/models/Trellis2/`. Expect 5–10 min download then ~30 s generation. Output `.glb` files appear in `~/ComfyUI/output/3D/`.

### Getting a watertight, print-ready mesh

The documented chain (`Generator → PostProcess Mesh → Mesh With Voxel To Trimesh → Mesh Texturing → Export Mesh`) is fine for viewing, but reportedly produces 7–9 M triangles and 10 M+ non-manifold edges — overlapping part geometry, e.g. a bolt mesh embedded inside a housing. `PostProcess Mesh`'s `repair_non_manifold_edges` / `remove_non_manifold_faces` / `unify_faces_orientation` flags can't resolve that, and the logs say so: `Is winding consistent? False` / `Mesh is not watertight, cannot fix inversion`.

That's structural, not a tuning problem. Those flags operate per-face on existing topology — they weld duplicate vertices and flip windings — but two interpenetrating solids aren't a defect in any single face, so there's nothing local to repair. **`Trellis2 - Reconstruct Mesh With Quad (GGUF)`** does a dual-contouring rebuild: it resamples into a voxel field and re-extracts the surface, so the output is manifold by construction. The node already ships in the pack — it's just missing from the recommended chain.

```
Generator
  → PostProcess Mesh (Cumesh — hygiene flags ONLY:
        remove_duplicate_faces / remove_infinite_vertices / remove_nan_vertices /
        remove_floaters / remove_small_connected_components = true
        repair / unify / merge flags = false — leave those to the rebuild)
  → Reconstruct Mesh With Quad (resolution: 512, remove_inner_faces: true, remove_floaters: true)
  → Simplify Mesh (target_face_num ~200–250k)
  → Mesh With Voxel To Trimesh
  → Mesh Texturing
  → Export Mesh
```

Reported to open clean in Blender and Bambu Studio with only minor auto-fixable residual edges, where the documented chain never did.

> ⚠️ Contributed by [@Irongate3D](https://github.com/Irongate3D) in [#4](https://github.com/toastmanAu/trellis-2-rocm-comfyui/issues/4) — not independently verified on the 7900 XTX test rig. Note `remove_infinite_vertices: true` needs the Step 5 patch `06`, or it crashes.

---

## Quant tiers — which one to pick

| `model_format` | Disk | VRAM working set | Notes |
|---|---|---|---|
| `GGUF Q4_K_M` | ~2.5 GB | ~6 GB | Smallest; surprisingly capable for shape, slightly soft textures |
| `GGUF Q5_K_M` | ~3 GB | ~7 GB | Good balance |
| `GGUF Q6_K` | ~3.5 GB | ~8 GB | Diminishing returns above this for shape |
| `GGUF Q8_0` | ~4.5 GB | ~10 GB | Near-BF16 quality |
| `Safetensors (FP8)` | ~4 GB | ~9 GB | Faster than GGUF on some GPUs |
| `Safetensors (BF16)` | ~8 GB | ~16 GB | Reference quality (needs Step 5 patch) |

**Voxel resolution** (`pipeline_type` field on `Trellis2MeshWithVoxelAdvancedGenerator_GGUF`) is independent of quant — `512` is fast (~30 s), `1024` is detailed (~90 s), `1024_cascade` is max quality (~3 min). Each resolution downloads a separate set of weight files on first use.

---

## Troubleshooting

**`No module named 'custom_rasterizer'`** — see Step 6.

**`IndexError: index 3 is out of bounds for axis 2 with size 3`** — `Trellis2PreProcessImage_GGUF` tried to read alpha on an RGB input. Fix: enable `remove_background: True`, OR upload a transparent PNG.

**Generation hangs at 85% in custom frontend integrations** — ComfyUI 0.18+ emits `execution_success` as the workflow-end WebSocket event, not the legacy null-node `executing`. Listen for both:

```python
elif msg["type"] == "execution_success" and msg["data"].get("prompt_id") == prompt_id:
    break
elif msg["type"] == "executing" and msg["data"].get("node") is None:
    break
```

**`HSA_STATUS_ERROR_INVALID_ISA`** — native extension built for wrong gfx target. Rebuild with the correct `PYTORCH_ROCM_ARCH=<your_gfx>`.

**`Entry Not Found for url: https://huggingface.co/...bf16_bf16.safetensors`** — Step 5 BF16 patch not applied.

**`Custom validation failed for node` — `device: 'True' not in [...]`** — Aero-Ex example workflow JSON has widget-position drift. See Step 8 heads-up.

**`HIPBLAS_STATUS_INVALID_VALUE`** on RDNA3 — add to your launch env:

```bash
export TORCH_BLAS_PREFER_HIPBLASLT=0
```

`hipBLASLt` has shape gaps on RDNA3 for certain matmul sizes; falling back to `hipBLAS` costs ~5–10 % on those matmuls but handles every shape.

**`eglGetDisplay() failed` / `Fatal Python error: Aborted` at Mesh Texturing** — `dr.RasterizeGLContext()` inside `texture_mesh()` aborts the whole ComfyUI process:

```
[F glutil.cpp:99] eglGetDisplay() failed
Fatal Python error: Aborted
```

Reported on WSL2 + gfx1100 and dug into thoroughly in [#5](https://github.com/toastmanAu/trellis-2-rocm-comfyui/issues/5). Ruled out: `EGL_PLATFORM` (confirmed correct via `gdb`'s `getenv()` at crash time), a wrong or shadowed `libEGL.so` (`strace` shows the right Mesa library opened), VRAM pressure, thread model, and every import in `nodes.py`. A standalone script replicating the identical import order and GPU workload succeeds every time; only the real ComfyUI process fails.

**Workaround** — create a GL context *early*, before ComfyUI's own startup work runs, and keep the reference alive at module scope. A context created before that point stays valid for the rest of the process:

```python
# FIRST lines of ~/ComfyUI/main.py, above every other import
import os
os.environ.setdefault("EGL_PLATFORM", "surfaceless")
try:
    import nvdiffrast.torch as _early_dr
    _EARLY_GLCTX = _early_dr.RasterizeGLContext()
    print("[EARLY WARMUP] GL context created successfully")
except Exception as _e:
    print(f"[EARLY WARMUP] GL context failed: {_e}")
```

Root cause is not established — best guess is that something in ComfyUI's early startup leaves the process in a state where the *first* EGL context creation fails. If you know why, [#5](https://github.com/toastmanAu/trellis-2-rocm-comfyui/issues/5) is open.

On a desktop with a connected display this generally isn't needed; headless and WSL2 setups are where it bites.

### RDNA4 / gfx1201

TRELLIS.2 also runs on RDNA4 (Radeon AI PRO R9700, ROCm 7.2.1) — see [bioritmovideo/trellis2-rocm-gfx1201](https://github.com/bioritmovideo/trellis2-rocm-gfx1201), which followed this guide's RDNA3 path. Two gotchas specific to that stack, both reported in [#2](https://github.com/toastmanAu/trellis-2-rocm-comfyui/issues/2):

- **Silent fp32 GEMM corruption for M > 2^19 rows** ([ROCm/ROCm#6595](https://github.com/ROCm/ROCm/issues/6595)) — no error, just wrong numbers. That repo carries a chunked-matmul workaround.
- **`PYTORCH_HIP_ALLOC_CONF=expandable_segments:True` produces silent NaNs** on this stack. Leave it off.

Benchmarks reported there: 512 ≈ 56 s, 1024_cascade ≈ 81 s warm, 3.4 GB peak VRAM. Not verified here — this guide's test rig is RDNA3.

---

## Beyond this guide

- **TRELLIS via SDNQ quants** — alternative quantization scheme; `Trellis2LoadModel_SDNQ` instead of `_GGUF`. Same install applies.
- **Mesh refinement** — `Trellis2MeshRefiner_GGUF` runs a second pass at higher voxel resolution conditioned on multiple views. Adds 1–2 min, recovers thin features.
- **Upstreaming patches 05 and 06** — both are small, clear, and not ROCm-specific (CUDA users hit them identically). Neither is fixed upstream as of `Aero-Ex/ComfyUI-Trellis2-GGUF@b3b9e951`. PR welcome from anyone with cycles.
- **Root-causing the EGL abort** — see [#5](https://github.com/toastmanAu/trellis-2-rocm-comfyui/issues/5). The warm-up works; nobody knows why it's needed.

---

## Credits

- [microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2) — the model
- [Aero-Ex/ComfyUI-Trellis2-GGUF](https://github.com/Aero-Ex/ComfyUI-Trellis2-GGUF) — ComfyUI integration with GGUF quants
- [egore/comfyui-trellis2-gguf-rocm](https://github.com/egore/comfyui-trellis2-gguf-rocm) — the ROCm install script + HIP patches this guide builds on
- [kijai/ComfyUI-Hunyuan3DWrapper](https://github.com/kijai/ComfyUI-Hunyuan3DWrapper) — source of the `custom_rasterizer` extension TRELLIS shares

**Contributors** — [@c1tr00z](https://github.com/c1tr00z) (caught the broken patches, [#1](https://github.com/toastmanAu/trellis-2-rocm-comfyui/issues/1)), [@bioritmovideo](https://github.com/bioritmovideo) (RDNA4/gfx1201 port, [#2](https://github.com/toastmanAu/trellis-2-rocm-comfyui/issues/2)), [@Irongate3D](https://github.com/Irongate3D) (node-pack bugs and the watertight chain, [#3](https://github.com/toastmanAu/trellis-2-rocm-comfyui/issues/3)–[#5](https://github.com/toastmanAu/trellis-2-rocm-comfyui/issues/5)).

If this guide saved you time, ⭐ star the repo and link upstream too.

## License

MIT — see [LICENSE](./LICENSE).
