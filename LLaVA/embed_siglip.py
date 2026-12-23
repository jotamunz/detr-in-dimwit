"""Reads the plans' drawings with a pretrained SigLIP 2 vision encoder, as a stand-in for the patches of
the d2g model's encoder.

The plans are those of an embeddings folder of the d2g model, in the same parts and order. The result is
an embeddings folder of its own, ``<embeddings>-siglip``, that holds only the patches and the seeds.

    uv run embed_siglip.py --embeddings ../results/runs/<encoder run>/embeddings/<embeddings>
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import SiglipVisionModel

ENCODER = "google/siglip2-base-patch16-256"
LAYER = -2
"""The encoder layer the patches are taken from, the second to last as in LLaVA"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", type=Path, required=True, help="the folder containing the d2g model's embeddings of the plans")
    parser.add_argument("--batch-size", type=int, default=256, help="drawings per forward pass")
    settings = parser.parse_args()
    embeddings = settings.embeddings.resolve()

    # Renamed once whole, so that a folder under its own name is always complete.
    siglip_embeddings = embeddings.with_name(embeddings.name + "-siglip")
    if siglip_embeddings.exists():
        raise FileExistsError("%s already exists" % siglip_embeddings)
    writing = embeddings.with_name(siglip_embeddings.name + ".partial")
    parts = sorted(part.name for part in embeddings.iterdir() if part.is_dir())

    plans_repo = json.loads((embeddings / "metadata.json").read_text())["repo"]
    drawings_folder = Path(snapshot_download(plans_repo, repo_type="dataset", allow_patterns="*_images.npy"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = SiglipVisionModel.from_pretrained(ENCODER, dtype=torch.float32).to(device).eval()
    side = encoder.config.image_size
    patch_count = (side // encoder.config.patch_size) ** 2

    for part in parts:
        (writing / part).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(embeddings / part / "seeds.npy", writing / part / "seeds.npy")

        drawings = np.load(drawings_folder / ("%s_images.npy" % part), mmap_mode="r")
        plan_count = len(np.load(embeddings / part / "seeds.npy"))
        if drawings.shape != (plan_count, side, side):
            raise ValueError("the drawings of %s are %s, not %s" % (part, drawings.shape, (plan_count, side, side)))
        patches = np.lib.format.open_memmap(
            writing / part / "patches.npy", mode="w+", dtype=np.float16, shape=(plan_count, patch_count, encoder.config.hidden_size)
        )

        for start in range(0, plan_count, settings.batch_size):
            batch = slice(start, start + settings.batch_size)
            grey = torch.from_numpy(np.array(drawings[batch])).to(device).float()
            # SigLIP reads three colour channels between -1 and 1.
            pixels = (grey / 127.5 - 1).unsqueeze(1).expand(-1, 3, -1, -1)
            with torch.inference_mode():
                layers = encoder(pixel_values=pixels, output_hidden_states=True).hidden_states
            patches[batch] = layers[LAYER].half().cpu().numpy()
        patches.flush()
        del patches  # Windows can't rename a folder while a file in it is mapped
        print("%s | embedded %d plans" % (part, plan_count), flush=True)

    metadata = {"model": ENCODER, "layer": LAYER, "repo": plans_repo}
    (writing / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    writing.rename(siglip_embeddings)
    print("written to %s" % siglip_embeddings)


if __name__ == "__main__":
    main()
