"""Second opinion on a filed vehicle's class: zero-shot CLIP ViT-L/14 over its three largest views.

Round 2026-12-12 (proc-iter-tmc/r1212, variant B7). The detector files real semis, dump trucks and
flatbeds as `car` on some cameras (MD 7: 701 truck-majority tracks, 40 filed as trucks) and calls
glare-lit cars heavy on others (DE 26 1043). CLIP overrides the filed class only when it is at least
70% sure the vehicle belongs to the other group; below that the detector's class stands. Its `bus`
vote is ignored for the override because a crop of a car stopped beside a school bus contains the bus.
Measured on 14 hand-counted hours: truck-share accuracy 53.7 -> 68.3 (design), -55.8 -> 44.3 (held out).

Weights (models/clip_vehicle_vitl14.pt, built by tools/export_vehicle_clip.py): the OpenAI ViT-L/14
image encoder plus the text embeddings of PROMPTS, precomputed, so no tokenizer or text tower ships.
An optional `probe` (round 12-14) is a linear head over the same embeddings, trained on labeled crops;
it scores beside zero-shot from the same image pass, and the TMC processor picks one head per video.
The encoder below is adapted from openai/CLIP model.py (MIT licence).
"""
import io
from collections import OrderedDict

import cv2
import torch
from PIL import Image
from torch import nn
from torchvision.transforms import CenterCrop, Compose, InterpolationMode, Normalize, Resize, ToTensor

CROPS_PER_TRACK = 3
CROP_MIN_CONF = 0.3
CROP_PAD = 0.08
OVERRIDE_MIN_MASS = 0.7
LIGHTS = ("car", "pickup_truck", "work_van", "motorcycle")
TRUCKS = ("articulated_truck", "single_unit_truck")
_BATCH = 64


class LayerNorm(nn.LayerNorm):
    def forward(self, x):
        orig_type = x.dtype
        return super().forward(x.type(torch.float32)).type(orig_type)


class QuickGELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model, n_head):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model)),
        ]))
        self.ln_2 = LayerNorm(d_model)

    def forward(self, x):
        h = self.ln_1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.ln_2(x))


class Transformer(nn.Module):
    def __init__(self, width, layers, heads):
        super().__init__()
        self.resblocks = nn.Sequential(*[ResidualAttentionBlock(width, heads) for _ in range(layers)])

    def forward(self, x):
        return self.resblocks(x)


class VisionTransformer(nn.Module):
    def __init__(self, input_resolution, patch_size, width, layers, heads, output_dim):
        super().__init__()
        self.input_resolution = input_resolution
        self.conv1 = nn.Conv2d(3, width, kernel_size=patch_size, stride=patch_size, bias=False)
        self.class_embedding = nn.Parameter(torch.empty(width))
        self.positional_embedding = nn.Parameter(torch.empty((input_resolution // patch_size) ** 2 + 1, width))
        self.ln_pre = LayerNorm(width)
        self.transformer = Transformer(width, layers, heads)
        self.ln_post = LayerNorm(width)
        self.proj = nn.Parameter(torch.empty(width, output_dim))

    def forward(self, x):
        x = self.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls = self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
        x = torch.cat([cls, x], dim=1) + self.positional_embedding.to(x.dtype)
        x = self.ln_pre(x).permute(1, 0, 2)
        x = self.transformer(x).permute(1, 0, 2)
        return self.ln_post(x[:, 0, :]) @ self.proj


class VehicleCrops:
    """The CROPS_PER_TRACK largest confident views of every track, JPEG-encoded, until the track settles.

    A track settles once it has been unseen for `settle_frames` (beyond the tracker's buffer, so the ID
    cannot come back); by then every filing for it, terminal recovery included, has happened.
    """

    def __init__(self, settle_frames):
        self.settle_frames = settle_frames
        self._best = {}
        self._last_seen = {}

    def add(self, frame_idx, img, ids, xyxy, confs):
        h, w = img.shape[:2]
        for i in range(len(ids)):
            tid = int(ids[i])
            self._last_seen[tid] = frame_idx
            if float(confs[i]) < CROP_MIN_CONF:
                continue
            x1, y1, x2, y2 = (float(v) for v in xyxy[i])
            area = (x2 - x1) * (y2 - y1)
            best = self._best.setdefault(tid, [])
            if len(best) >= CROPS_PER_TRACK and area <= best[-1][0]:
                continue
            px, py = CROP_PAD * (x2 - x1), CROP_PAD * (y2 - y1)
            a, b = max(0, int(x1 - px)), max(0, int(y1 - py))
            c, d = min(w, int(x2 + px)), min(h, int(y2 + py))
            if c - a < 8 or d - b < 8:
                continue
            ok, jpg = cv2.imencode(".jpg", img[b:d, a:c], [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                continue
            best.append((area, jpg.tobytes()))
            best.sort(key=lambda t: -t[0])
            del best[CROPS_PER_TRACK:]

    def pop_settled(self, frame_idx):
        """{track: [jpeg]} for tracks unseen since frame_idx - settle_frames, forgotten afterwards."""
        horizon = frame_idx - self.settle_frames
        done = [t for t, f in self._last_seen.items() if f < horizon]
        out = {}
        for tid in done:
            del self._last_seen[tid]
            best = self._best.pop(tid, None)
            if best:
                out[tid] = [jpg for _a, jpg in best]
        return out

    def pop_all(self):
        out = {tid: [jpg for _a, jpg in best] for tid, best in self._best.items() if best}
        self._best.clear()
        self._last_seen.clear()
        return out


class VehicleClip:
    def __init__(self, weights_path, device=None):
        ck = torch.load(weights_path, map_location="cpu", weights_only=True)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else (
                "mps" if torch.backends.mps.is_available() else "cpu")
        with torch.device("meta"):
            vit = VisionTransformer(**ck["config"])
        # assign=True keeps each saved tensor's dtype: the OpenAI half-precision layout (fp16 matmuls,
        # fp32 LayerNorm and embeddings) is what the thresholds were measured with.
        vit.load_state_dict(ck["visual"], assign=True)
        if device == "cpu":
            vit.float()
        self.vit = vit.to(device).eval()
        self.device = device
        self.dtype = vit.conv1.weight.dtype
        self.text = ck["text_features"].float().to(device)
        self.prompt_classes = list(ck["prompt_classes"])
        self.classes = list(OrderedDict.fromkeys(self.prompt_classes))
        probe = ck.get("probe")
        self.probe = None if probe is None else (
            probe["weight"].float().to(device), probe["bias"].float().to(device), list(probe["classes"]))
        self.heads = ["zero_shot"] + (["probe"] if self.probe else [])
        n = vit.input_resolution
        self.prep = Compose([
            Resize(n, interpolation=InterpolationMode.BICUBIC), CenterCrop(n), ToTensor(),
            Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
        ])

    @torch.no_grad()
    def _crop_probs(self, jpegs):
        ims = torch.stack([self.prep(Image.open(io.BytesIO(j)).convert("RGB")) for j in jpegs]).to(self.device)
        f = self.vit(ims.type(self.dtype)).float()
        f = f / f.norm(dim=-1, keepdim=True)
        p = (100.0 * f @ self.text.T).softmax(dim=-1).cpu().tolist()
        out = []
        for row in p:
            d = dict.fromkeys(self.classes, 0.0)
            for cls, v in zip(self.prompt_classes, row):
                d[cls] += v
            out.append({"zero_shot": d})
        if self.probe:
            w, b, classes = self.probe
            for d, row in zip(out, (f @ w.T + b).softmax(dim=-1).cpu().tolist()):
                d["probe"] = dict(zip(classes, row))
        return out

    def class_probs(self, crops_by_track):
        """{track: [jpeg]} -> {track: {head: {class: prob}}}, each track's crops averaged per head."""
        flat = [(tid, j) for tid, jpegs in crops_by_track.items() for j in jpegs]
        sums = {}
        for i in range(0, len(flat), _BATCH):
            chunk = flat[i:i + _BATCH]
            for (tid, _j), by_head in zip(chunk, self._crop_probs([j for _t, j in chunk])):
                acc = sums.setdefault(tid, [{h: dict.fromkeys(self.classes, 0.0) for h in by_head}, 0])
                for h, probs in by_head.items():
                    for cls, v in probs.items():
                        acc[0][h][cls] += v
                acc[1] += 1
        return {tid: {h: {c: v / n for c, v in s.items()} for h, s in heads.items()}
                for tid, (heads, n) in sums.items()}

    def release(self):
        del self.vit
        self.vit = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def clip_override(vehicle_class, probs, artic_subtype=None):
    """The filed class, replaced only when CLIP is OVERRIDE_MIN_MASS sure of the other group.

    A new truck class carries no FHWA suffix (no axle read was taken for a vehicle filed as light), so
    it reports as the base class's default bin.
    """
    if not probs:
        return vehicle_class
    base = vehicle_class.split("_fhwa")[0]
    cls = vehicle_class
    if base in LIGHTS + ("heavy_pickup",):
        if sum(probs.get(k, 0.0) for k in TRUCKS) >= OVERRIDE_MIN_MASS:
            cls = max(TRUCKS, key=lambda k: probs.get(k, 0.0))
    elif base in TRUCKS + ("bus",):
        if sum(probs.get(k, 0.0) for k in LIGHTS) >= OVERRIDE_MIN_MASS:
            cls = max(LIGHTS, key=lambda k: probs.get(k, 0.0))
    if cls == "articulated_truck" and artic_subtype:
        cls = artic_subtype
    return cls
