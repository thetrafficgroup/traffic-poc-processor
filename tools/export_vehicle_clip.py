"""Build models/clip_vehicle_vitl14.pt for utils/vehicle_clip.py.

Needs the `clip` package (OpenAI CLIP) where it runs; the processor image does not. Text embeddings
are computed on the device the thresholds were measured on (Apple MPS, half precision), so the file
reproduces proc-iter-tmc/r1212/clip_classify.py exactly.

The optional probe is a linear head over the same image embeddings, trained on labeled crops by
proc-iter-tmc/r1214/export_probe.py (weight [classes, 768], bias, classes).

    python tools/export_vehicle_clip.py out.pt [probe.pt]
    aws s3 cp out.pt s3://<bucket>/models/clip_vehicle_vitl14.pt
"""
import sys

import clip
import torch

PROMPTS = {
    "car": ["a car", "a sedan", "an SUV", "a minivan", "a hatchback"],
    "pickup_truck": ["a pickup truck"],
    "work_van": ["a cargo van", "a delivery van", "a white work van"],
    "bus": ["a bus", "a school bus", "a transit bus"],
    "single_unit_truck": ["a box truck", "a dump truck", "a garbage truck", "a straight truck"],
    "articulated_truck": ["a semi truck pulling a trailer", "a tractor trailer", "an 18-wheeler truck"],
    "motorcycle": ["a motorcycle"],
}
TEMPLATE = "a traffic camera photo of {}"


def main(out_path, probe_path=None):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model, _ = clip.load("ViT-L/14", device=device)
    names = [c for c, ps in PROMPTS.items() for _p in ps]
    texts = [TEMPLATE.format(p) for ps in PROMPTS.values() for p in ps]
    with torch.no_grad():
        tf = model.encode_text(clip.tokenize(texts).to(device)).float()
        tf /= tf.norm(dim=-1, keepdim=True)
    v = model.visual
    config = dict(
        input_resolution=v.input_resolution,
        patch_size=v.conv1.kernel_size[0],
        width=v.conv1.out_channels,
        layers=len(v.transformer.resblocks),
        heads=v.conv1.out_channels // 64,
        output_dim=v.proj.shape[1],
    )
    ck = {
        "config": config,
        "visual": {k: t.detach().cpu() for k, t in v.state_dict().items()},
        "text_features": tf.cpu(),
        "prompt_classes": names,
    }
    if probe_path:
        p = torch.load(probe_path, map_location="cpu")
        ck["probe"] = {"weight": p["weight"].float(), "bias": p["bias"].float(), "classes": list(p["classes"])}
    torch.save(ck, out_path)
    print(out_path, config, len(names), "prompts")


if __name__ == "__main__":
    main(*sys.argv[1:3])
