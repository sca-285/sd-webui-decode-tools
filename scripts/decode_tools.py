"""Decode Tools: tiled VAE decode and TAESD decode.

Decodes the final latents after sampling (Hires fix included) in place of the
WebUI's default decode. The decoders are in lib_decode/decode.py.
"""

import os
import sys
import traceback

import gradio as gr
from modules import script_callbacks, scripts
from modules.ui_components import InputAccordion

EXTENSION_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if EXTENSION_ROOT not in sys.path:
    sys.path.insert(0, EXTENSION_ROOT)

from lib_decode import decode  # noqa: E402

TAG = "[Decode Tools]"
ARGS = ["decoder", "tile", "overlap", "seamfree"]
KEYS = {"decoder": "Decode with", "tile": "Decode tile", "overlap": "Decode overlap",
        "seamfree": "Decode seam-free"}
DEFAULTS = {"decoder": decode.FULL, "tile": 1024, "overlap": 128, "seamfree": False}

SUPPORT = {"forge": "SD 1.x and SDXL.", "reforge": "SD 1.x, SDXL and Flux.",
           "reforge-comfy": "all image models (TAESD: SD 1.x and SDXL).",
           "neo": "all image models (TAESD: where the WebUI has one for the model)."}


def resolve(p, enabled, values):
    v = {n: getattr(p, f"decode_tools_{n}", values[n]) for n in ARGS}
    return bool(getattr(p, "decode_tools_enabled", enabled)), v


def infotext(v):
    out = {}
    if v["decoder"] != decode.FULL:
        out[KEYS["decoder"]] = v["decoder"]
    if v["decoder"] == decode.TILED:
        out[KEYS["tile"]] = int(v["tile"])
        out[KEYS["overlap"]] = int(v["overlap"])
        if v["seamfree"]:
            out[KEYS["seamfree"]] = True
    return out


def paste_value(name):
    def get(params):
        if KEYS["decoder"] not in params:
            return None
        value = params.get(KEYS[name], DEFAULTS[name])
        if name == "seamfree":
            return str(value).lower() in ("true", "1")
        if name == "decoder" and value not in decode.DECODERS:
            return None
        return value
    return get


class Script(scripts.Script):
    sorting_priority = 90   # late: other post_sample scripts see the latents first

    def title(self):
        return "Decode Tools"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        tab = "img2img" if is_img2img else "txt2img"

        def eid(name):
            return f"decode_tools_{name}_{tab}"

        with InputAccordion(False, label="Decode Tools (tiled VAE, TAESD)",
                            elem_id=f"decode_tools_{tab}") as enabled:
            gr.Markdown(f"*Chooses how the finished image is decoded. Works with: {SUPPORT[decode.host()]}*",
                        elem_classes=["decode-tools-hint"])
            decoder = gr.Radio(decode.DECODERS, value=decode.FULL, label="Decoder", elem_id=eid("decoder"),
                               info="Tiled: big images on less VRAM. TAESD: very fast, a little softer; for "
                                    "drafts and large batches.")
            tile = gr.Slider(minimum=256, maximum=2048, step=64, value=1024, label="Tile size (px)",
                             elem_id=eid("tile"), info="Tiled only. Smaller uses less VRAM, takes a little longer.")
            overlap = gr.Slider(minimum=32, maximum=256, step=16, value=128, label="Tile overlap (px)",
                                elem_id=eid("overlap"), info="Tiled only. Blended edges; 128 hides seams.")
            seamfree = gr.Checkbox(value=False, label="Seam-free (3 passes)", elem_id=eid("seamfree"),
                                   info="Tiled only. Averages three tilings, as the WebUI's own fallback does; "
                                        "3x slower.")

        comps = dict(decoder=decoder, tile=tile, overlap=overlap, seamfree=seamfree)
        self.infotext_fields = [(enabled, lambda d: KEYS["decoder"] in d)]
        self.infotext_fields += [(comps[n], paste_value(n)) for n in ARGS]
        self.paste_field_names = list(KEYS.values())
        return [enabled] + [comps[n] for n in ARGS]

    def post_sample(self, p, ps, *args, **kwargs):
        if len(args) < 1 + len(ARGS):          # called without this script's arguments (some API calls)
            return
        enabled, v = resolve(p, args[0], dict(zip(ARGS, args[1:])))
        if not enabled or v["decoder"] == decode.FULL or getattr(ps.samples, "already_decoded", False):
            return
        _, reason = decode.supported(p.sd_model)
        if reason:
            print(f"{TAG} skipped: {reason}.")
            return
        samples = ps.samples
        used = dict(v)

        method = v["decoder"]
        if method == decode.TAESD:
            why = decode.taesd_available(p.sd_model, samples)
            if why:
                print(f"{TAG} TAESD not used ({why}); decoded with the full VAE.")
                used["decoder"] = decode.FULL
            else:
                try:
                    ps.samples = decode.decode_taesd(p, samples)
                except Exception as exc:
                    traceback.print_exc()
                    print(f"{TAG} TAESD failed ({exc}); decoded with the full VAE.")
                    used["decoder"] = decode.FULL
        elif method == decode.TILED:
            try:
                ps.samples = decode.decode_tiled(p, samples, int(v["tile"]), int(v["overlap"]),
                                                 3 if v["seamfree"] else 1)
            except Exception as exc:
                traceback.print_exc()
                print(f"{TAG} tiled decode failed ({exc}); decoded normally.")
                used["decoder"] = decode.FULL
        p.extra_generation_params.update(infotext(used))


# ------------------------------------------------------------------ X/Y/Z plot

def make_axis_options():
    xyz = next(x for x in scripts.scripts_data
               if x.script_class.__module__ in ("xyz_grid.py", "scripts.xyz_grid")).module
    if any(x.label.startswith(TAG) for x in xyz.axis_options):
        return

    def field(name):
        def apply(p, x, xs):
            setattr(p, f"decode_tools_{name}", x)
            p.decode_tools_enabled = True
        return apply

    def confirm_decoder(p, xs):
        for x in xs:
            if x not in decode.DECODERS:
                raise RuntimeError(f"Unknown decoder: {x}")

    xyz.axis_options.extend([
        xyz.AxisOption(f"{TAG} Decoder", str, field("decoder"), confirm=confirm_decoder,
                       choices=lambda: list(decode.DECODERS)),
        xyz.AxisOption(f"{TAG} Tile size", int, field("tile")),
    ])


def _before_ui():
    try:
        make_axis_options()
    except Exception as exc:
        traceback.print_exc()
        print(f"{TAG} X/Y/Z plot support not added: {exc}")


script_callbacks.on_before_ui(_before_ui)
