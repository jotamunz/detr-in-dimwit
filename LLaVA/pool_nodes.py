"""Pools the encoder's patches into node tokens, as a stand-in for the nodes the d2g model's decoder wrote.

Every predicted node with coordinates becomes the average of the patches where it lies in the drawing.
The nodes without coordinates, the rooms and balconies, keep the token of the decoder. The result is an
embeddings folder of its own, ``<embeddings>-pooled``, that holds everything but the relationships.

    uv run pool_nodes.py --embeddings ../results/runs/<encoder run>/embeddings/<embeddings>
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

PATCHES_PER_SIDE = 8
PATCH_SIZE = 32
"""The side of a patch in the units of the predicted coordinates"""
POINTS_PER_SIDE = 9
"""Every node is read at a grid of points, stretched over its box, or along its line if it is flat"""
UNCHANGED_FILES = ("seeds.npy", "patches.npy", "node_offsets.npy", "predicted_records.jsonl")


def pool(patches, corners):
    """
    Reads the patches at every point of a node's grid, interpolating between the four nearest patch
    centres, and averages the points.

    :param patches: ``(patches, embedding)`` of one plan, column by column
    :param corners: ``(nodes, 2, 2)``, the first and last ``(x, y)`` of every node
    :return: ``(nodes, embedding)``
    """
    steps = (np.arange(POINTS_PER_SIDE) + 0.5) / POINTS_PER_SIDE
    first, last = corners[:, 0], corners[:, 1]
    points = first[..., None] + (last - first)[..., None] * steps

    # Measured in patches from the centre of the first one. Beyond the outer centres the outer patch counts alone.
    positions = np.clip(points / PATCH_SIZE - 0.5, 0, PATCHES_PER_SIDE - 1)
    closeness = np.maximum(0, 1 - np.abs(positions[..., None] - np.arange(PATCHES_PER_SIDE)))

    # The average over the grid is the product of the averages along x and along y.
    columns, rows = closeness.mean(axis=2).swapaxes(0, 1)
    weights = columns[:, :, None] * rows[:, None, :]
    return weights.reshape(len(corners), -1) @ patches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", type=Path, required=True, help="the folder containing the pregenerated embeddings")
    embeddings = parser.parse_args().embeddings.resolve()

    # Renamed once whole, so that a folder under its own name is always complete.
    pooled_embeddings = embeddings.with_name(embeddings.name + "-pooled")
    if pooled_embeddings.exists():
        raise FileExistsError("%s already exists" % pooled_embeddings)
    writing = embeddings.with_name(pooled_embeddings.name + ".partial")
    parts = sorted(part.name for part in embeddings.iterdir() if part.is_dir())

    has_coordinates = {}
    decoder_length, pooled_length = 0.0, 0.0
    for part in parts:
        (writing / part).mkdir(parents=True, exist_ok=True)
        for file in UNCHANGED_FILES:
            shutil.copyfile(embeddings / part / file, writing / part / file)

        patches = np.load(embeddings / part / "patches.npy", mmap_mode="r")
        offsets = np.load(embeddings / part / "node_offsets.npy")
        decoder_nodes = np.load(embeddings / part / "node_predictions.npy", mmap_mode="r")
        nodes = np.lib.format.open_memmap(
            writing / part / "node_predictions.npy", mode="w+", dtype=decoder_nodes.dtype, shape=decoder_nodes.shape
        )
        has_coordinates[part] = np.zeros(len(nodes), dtype=bool)

        with open(embeddings / part / "predicted_records.jsonl") as records:
            for plan, record in enumerate(records):
                plan_nodes = json.loads(record)["nodes"]
                start, end = offsets[plan:plan + 2]
                if len(plan_nodes) != end - start:
                    raise ValueError("the record of plan %d in %s doesn't match its node embeddings" % (plan, part))
                located = np.array(["points" in node for node in plan_nodes])
                corners = np.array([node["points"] for node in plan_nodes if "points" in node])

                decoder_tokens = decoder_nodes[start:end].astype(np.float32)
                pooled_tokens = pool(patches[plan].astype(np.float32), corners)
                if part.startswith("train"):
                    decoder_length += np.linalg.norm(decoder_tokens[located], axis=1).sum()
                    pooled_length += np.linalg.norm(pooled_tokens, axis=1).sum()

                tokens = decoder_tokens.copy()
                tokens[located] = pooled_tokens
                nodes[start:end] = tokens
                has_coordinates[part][start:end] = located
        nodes.flush()
        print("%s | pooled %d of %d nodes" % (part, has_coordinates[part].sum(), len(nodes)), flush=True)

    # Bring the pooled tokens to the average length of the decoder's, which they share a projector with.
    scale = decoder_length / pooled_length
    for part in parts:
        nodes = np.load(writing / part / "node_predictions.npy", mmap_mode="r+")
        for start in range(0, len(nodes), 100_000):
            rows = slice(start, start + 100_000)
            nodes[rows] = np.where(has_coordinates[part][rows, None], nodes[rows] * scale, nodes[rows])
        nodes.flush()
        del nodes  # Windows can't rename a folder while a file in it is mapped

    metadata = json.loads((embeddings / "metadata.json").read_text())
    metadata |= {"pooledFrom": embeddings.name, "pooledScale": scale}
    (writing / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    writing.rename(pooled_embeddings)
    print("scaled by %.3f, written to %s" % (scale, pooled_embeddings))


if __name__ == "__main__":
    main()
