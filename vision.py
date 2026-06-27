"""Open-world object identification by SIGHT (Phase 4).

Replaces the hard-coded catalog: instead of being TOLD what each object is, the
robot LOOKS. We number each segmented object on the camera image and ask a
vision-language model (Groq Llama-4 Scout) to describe each one — colour, what it
is, and the manipulation-relevant properties (can you stack on it? does it roll?).

Identity is cached per body id (objects don't change), so the VLM is consulted
only the first time a new object is seen. Everything degrades gracefully: if the
VLM is unavailable or unsure, the caller falls back to the catalog.
"""

import io
import os
import json
import base64

from PIL import Image, ImageDraw, ImageFont

from runlog import get_log

log = get_log("robot.vision")

VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"

PROMPT = """You are the eyes of a robot arm looking down at a table.
Each object the robot can pick up is outlined and labeled with a NUMBER.
For EACH number, identify the object from what you SEE.

Return ONLY JSON: a map from the number (as a string) to:
  {"color":"<main colour, one word>",
   "shape":"<short name, e.g. 'soup can', 'banana', 'bottle', 'box'>",
   "can_stack":<true if it has a flat, stable top you could stack on; false if rounded/irregular>,
   "rolls":<true if it is rounded and would roll or tip if laid down; else false>}
Judge from the picture. Example: {"1":{"color":"yellow","shape":"banana","can_stack":false,"rolls":true}}"""


class VisionIdentifier:
    def __init__(self, client, model=VISION_MODEL):
        self.client = client
        self.model = model
        self._cache = {}          # body_id -> identity dict

    def identify_all(self, rgb, regions):
        """regions: [{'id', 'bbox': (x0,y0,x1,y1)}]. Returns {id: identity}.
        Only calls the VLM when at least one object hasn't been identified yet."""
        unknown = [r for r in regions if r['id'] not in self._cache]
        if unknown:
            try:
                fresh = self._ask_vlm(rgb, unknown)
                self._cache.update(fresh)
            except Exception as e:
                log.warning("VISION identify failed (%s) — caller falls back", e)
        return {r['id']: self._cache[r['id']]
                for r in regions if r['id'] in self._cache}

    # ---- internals ----
    def _ask_vlm(self, rgb, regions):
        h, w = rgb.shape[:2]
        # Crop tightly around the objects and zoom in — they're small in the full
        # frame, and a VLM identifies them far better when they fill the image.
        pad = 28
        x0 = max(0, min(r['bbox'][0] for r in regions) - pad)
        y0 = max(0, min(r['bbox'][1] for r in regions) - pad)
        x1 = min(w, max(r['bbox'][2] for r in regions) + pad)
        y1 = min(h, max(r['bbox'][3] for r in regions) + pad)
        crop = Image.fromarray(rgb[y0:y1, x0:x1]).convert("RGB")
        scale = min(4.0, max(1.0, 1100.0 / max(1, crop.width)))
        if scale > 1.0:
            crop = crop.resize((int(crop.width * scale), int(crop.height * scale)))
        draw = ImageDraw.Draw(crop)
        try:
            font = ImageFont.load_default(size=22)
        except Exception:
            font = ImageFont.load_default()

        num_to_id = {}
        for i, r in enumerate(regions, start=1):
            num_to_id[str(i)] = r['id']
            bx0, by0, bx1, by1 = r['bbox']
            sx0, sy0 = (bx0 - x0) * scale, (by0 - y0) * scale
            sx1, sy1 = (bx1 - x0) * scale, (by1 - y0) * scale
            draw.rectangle([sx0, sy0, sx1, sy1], outline=(0, 255, 0), width=3)
            tx, ty = sx0, max(0, sy0 - 22)
            draw.rectangle([tx, ty, tx + 22, ty + 20], fill=(0, 255, 0))
            draw.text((tx + 5, ty + 1), str(i), fill=(0, 0, 0), font=font)

        buf = io.BytesIO()
        crop.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()

        chat = self.client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": [
                {"type": "text", "text": PROMPT},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ]}],
        )
        raw = chat.choices[0].message.content
        data = json.loads(raw)
        out = {}
        for num, ident in data.items():
            oid = num_to_id.get(str(num))
            if oid is None or not isinstance(ident, dict):
                continue
            out[oid] = {
                'color': str(ident.get('color', 'unknown')).lower(),
                'shape': str(ident.get('shape', 'object')).lower(),
                'flat_top': bool(ident.get('can_stack', True)),
                'rolls': bool(ident.get('rolls', False)),
            }
            log.info("VISION saw id %s: %s %s (stack=%s rolls=%s)", oid,
                     out[oid]['color'], out[oid]['shape'],
                     out[oid]['flat_top'], out[oid]['rolls'])
        return out
