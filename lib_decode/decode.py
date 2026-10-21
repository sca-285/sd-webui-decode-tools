"""The decode step, done by this extension instead of the WebUI's default.

Runs in the script's post_sample hook: the WebUI then skips its own decode
(the samples come back marked as already decoded, the same way Neo's PiD
does it). Two decoders:

  tiled  the model's own VAE, one tile at a time with feathered overlaps. The
         WebUI's decode path is reused; only the VAE's decode call is swapped
         for the tiled one while it runs, so scaling, NaN checks and output
         format stay the WebUI's.
  TAESD  the WebUI's own tiny-autoencoder decoder (the one used for live
         previews), chosen for the loaded model.
"""

from __future__ import annotations

import importlib.util
import sys

import torch

FULL = "Full VAE"
TILED = "Tiled VAE"
TAESD = "TAESD (fast)"
DECODERS = [FULL, TILED, TAESD]


def host():
    if importlib.util.find_spec("ldm_patched") is not None:
        return "reforge"
    try:
        if importlib.util.find_spec("backend.nn.wan") is not None:
            return "neo"
    except Exception:
        pass
    return "forge"


ALLOWED = {"forge": {"sd1", "sdxl"}, "reforge": {"sd1", "sdxl", "flux"}, "neo": None}   # None: all
FAMILY_NAMES = {"sd1": "SD 1.x", "sdxl": "SDXL", "flux": "Flux", "flux2": "Flux 2", "wan": "Wan / Qwen",
                "other": "this model"}


def latent_format(sd_model):
    for get in (lambda m: m.model_config.latent_format,
                lambda m: m.forge_objects.unet.model.model_config.latent_format):
        try:
            lf = get(sd_model)
        except Exception:
            continue
        if lf is not None:
            return lf
    return None


def family(lf):
    name = type(lf).__name__.lower() if lf is not None else ""
    if name == "sd15":
        return "sd1"
    if name.startswith("sdxl"):
        return "sdxl"
    if name == "flux":
        return "flux"
    if name.startswith("flux2"):
        return "flux2"
    if name.startswith("wan"):
        return "wan"
    return "other" if lf is not None else None


def supported(sd_model):
    """(family, reason it is not supported or None)."""
    fam = family(latent_format(sd_model))
    if fam is None:
        return None, "no model loaded"
    allowed = ALLOWED[host()]
    if allowed is not None and fam not in allowed:
        return fam, f"{FAMILY_NAMES.get(fam, fam)} is not supported on this WebUI"
    return fam, None


# ------------------------------------------------------------------ tiled VAE

def _tiled_scale(vae):
    mod = sys.modules.get(type(vae).__module__)
    fn = getattr(mod, "tiled_scale", None)
    if fn is None:
        from ldm_patched.modules.utils import tiled_scale as fn   # reForge keeps it in utils
    return fn


def _load(vae):
    mod = sys.modules.get(type(vae).__module__)
    mm = getattr(mod, "memory_management", None) or getattr(mod, "model_management", None)
    if mm is not None and hasattr(mm, "load_models_gpu"):
        mm.load_models_gpu([vae.patcher])


def _ratio(vae):
    r = getattr(vae, "upscale_ratio", None)
    if isinstance(r, (int, float)):
        return r
    r = getattr(vae, "downscale_ratio", 8)
    return r if isinstance(r, (int, float)) else 8


def tiled_decode_fn(vae, tile_px, overlap_px, passes):
    """A replacement for vae.decode(samples) -> (B, H, W, 3) in 0..1."""
    original_tiled = vae.decode_tiled

    def decode(samples):
        ratio = _ratio(vae)
        tile = max(8, int(round(tile_px / ratio)))
        overlap = max(1, min(tile // 2 - 1, int(round(overlap_px / ratio))))
        if samples.ndim != 4:                     # video / 3D latents: the WebUI's own tiling
            return original_tiled(samples, tile_x=tile, tile_y=tile, overlap=overlap)
        _load(vae)
        tiled_scale = _tiled_scale(vae)

        def fn(a):
            return vae.first_stage_model.decode(a.to(vae.vae_dtype).to(vae.device)).float()

        shapes = [(tile, tile)]
        if passes >= 3:
            shapes += [(tile // 2, tile * 2), (tile * 2, tile // 2)]
        out = None
        for tx, ty in shapes:
            part = tiled_scale(samples, fn, tile_x=tx, tile_y=ty, overlap=overlap, upscale_amount=ratio,
                               output_device=vae.output_device)
            out = part if out is None else out + part
        out = out / len(shapes)
        if hasattr(vae, "process_output"):
            out = vae.process_output(out)
        else:
            out = torch.clamp((out + 1.0) / 2.0, 0.0, 1.0)
        return out.to(vae.output_device).movedim(1, -1)

    return decode


def decode_tiled(p, samples, tile_px, overlap_px, passes):
    from modules import devices, processing
    vae = p.sd_model.forge_objects.vae
    vae.decode = tiled_decode_fn(vae, tile_px, overlap_px, passes)
    try:
        return processing.decode_latent_batch(p.sd_model, samples, target_device=devices.cpu, check_for_nans=True)
    finally:
        vae.__dict__.pop("decode", None)


# ------------------------------------------------------------------ TAESD

def taesd_available(sd_model, samples):
    """None if the WebUI's TAESD can decode these latents, else the reason."""
    if samples.ndim != 4:
        return "TAESD here decodes still images only"
    lf = latent_format(sd_model)
    name = getattr(lf, "taesd_decoder_name", None)
    if not name:
        return "no TAESD decoder exists for this model"
    h = host()
    if h == "reforge" and samples.shape[1] != 4:
        return "this WebUI's TAESD handles 4-channel latents only"
    if h == "forge" and name not in ("taesd_decoder", "taesdxl_decoder", "taesd3_decoder", "taef1_decoder"):
        return f"this WebUI has no {name}"
    return None


def decode_taesd(p, samples):
    from modules import devices, processing, sd_samplers_common, sd_vae_taesd
    if sd_vae_taesd.decoder_model() is None:          # download failed: the WebUI would fall back to a rough preview
        raise RuntimeError("the TAESD decoder could not be loaded")
    out = sd_samplers_common.samples_to_images_tensor(samples, 3, p.sd_model)
    decoded = processing.DecodedSamples()
    for x in out.to(devices.cpu):
        decoded.append(x)
    return decoded
