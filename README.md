# Decode Tools

Choose how a finished latent is decoded into an image in **Forge, reForge and Forge Neo**. Decode Tools provides the usual full VAE decode, a tiled VAE decode for large images, and the fast TAESD decoder where the loaded model and WebUI support it.

<img src="docs/panel.webp" width="560" alt="The Decode Tools panel with Tiled VAE chosen">

## Quick start

1. Enable **Decode Tools** in the generation panel.
2. Choose **Full VAE**, **Tiled VAE** or **TAESD (fast)**.
3. Generate as usual.

**Full VAE** is the default and leaves the WebUI's normal decoding behaviour in place.

## Decoders

| Decoder | Best for | Trade-off |
|---|---|---|
| **Full VAE** | Normal generation and maximum fidelity to the model's VAE decode path. | Uses the standard decode path and its normal VRAM requirements. |
| **Tiled VAE** | Large images or upscales on systems with limited VRAM. | Decodes tiles with overlap and blends the edges. Very small tiles may take longer; inspect for seams. |
| **TAESD (fast)** | Drafts, large batches and X/Y/Z grids where speed matters more than fine detail. | Usually faster but can produce a softer result. Only available for model families with a compatible TAESD decoder. |

### Tiled VAE settings

- **Tile size:** smaller tiles generally reduce peak VRAM use but can increase processing time.
- **Tile overlap:** gives neighbouring tiles room to blend and helps reduce visible seams.
- **Seam-free:** decodes three offset tilings and combines them. It is more expensive, so use it when seams are visible.

## Compatibility

| Model family | Forge | reForge (Gradio 6, `comfy/` backend) | reForge (older, `ldm_patched`) | Forge Neo |
|---|---|---|---|---|
| SD 1.x and SDXL | Yes | Yes | Yes | Yes |
| Flux | Not supported by this package | Yes | Yes | Yes |
| Other image models | Not supported by this package | Supported by the tiled decoder | Not supported by this package | Supported by the tiled decoder where the WebUI backend provides the required path |

On the Gradio 6 reForge, TAESD covers SD 1.x and SDXL only (the WebUI's TAESD takes 4-channel latents).

TAESD availability is model-specific. If no compatible decoder is available or loading fails, the extension reports the reason in the console and falls back to the full VAE. TAESD is for still images only.

## Notes

- The decoder is applied at the final decode stage, including the finished results of Hires fix for txt2img and img2img.
- Decoder and tile settings are stored in PNG generation information and can be restored by pasting it back. X/Y/Z plot axes are available for Decoder and Tile size.
- If another extension has already decoded the latent, Decode Tools steps aside rather than decoding the image again.

## Credits and licence

TAESD is by Ollin Boer Bohan ([madebyollin](https://github.com/madebyollin)). See `NOTICE.md` for details. This extension is released under the MIT License; see `LICENSE`.
