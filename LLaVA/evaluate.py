"""Writes the answers a model trained by ``train_lora.py`` gives to the questions of a split, for
``score.py`` to score. Every answer is written from the conversation up to it as the dataset has it, its
earlier answers included, never from what the model wrote before.

The run's last update is read, or the one given, its adapters merged into the language model, and the plans are read as the
layer types it has projectors for, from the embeddings it was trained on. The answers go to
``<run>/evaluation/<split>-<update>/predictions.jsonl``, a line per question with its ``id``, the plan's
seed and the question's number as in ``5000123-07``, and the ``prediction``.

    uv run evaluate.py ../results/runs/<encoder run>/llava/<run family>/lora/<run name>
"""

import argparse
import json
from itertools import batched
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from collator import PLACEHOLDERS, format_conversation
from dataset import PlanConversations
from model import LLaVA
from train_lora import DATASET_QA

MAX_NEW_TOKENS = 80
"""Safety cutoff for generated text"""


def main():
    arguments = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    arguments.add_argument("run", type=Path, help="the folder of a train_lora.py run")
    arguments.add_argument("--split", default="test")
    arguments.add_argument("--update", type=int, help="the update to read, by default the last")
    arguments.add_argument("--batch-size", type=int, default=32, help="answers written together")
    settings = arguments.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    updates = {int(path.name): path for path in settings.run.iterdir() if path.name.isdigit()}
    update = updates[max(updates) if settings.update is None else settings.update]
    checkpoint = torch.load(update / "projector.pt", map_location="cpu")
    layer_types = list(checkpoint["projectors"])
    embeddings = Path(json.loads((settings.run / "metadata.json").read_text())["embeddings"])
    print("reading %s, trained for %s on the %s" % (update, checkpoint["language_model"], ", ".join(layer_types)))

    tokenizer = AutoTokenizer.from_pretrained(checkpoint["language_model"])
    pretrained = AutoModelForCausalLM.from_pretrained(checkpoint["language_model"], dtype=torch.bfloat16)
    language_model = PeftModel.from_pretrained(pretrained, update).merge_and_unload()
    dataset = PlanConversations(settings.split, embeddings, DATASET_QA, layer_types)
    placeholders = {layer_type: tokenizer.convert_tokens_to_ids(PLACEHOLDERS[layer_type]) for layer_type in layer_types}
    model = LLaVA(language_model, placeholders, element_embedding=dataset[0].elements[layer_types[0]].shape[-1])
    for layer_type, projector in checkpoint["projectors"].items():
        model.projectors[layer_type].load_state_dict(projector)
    model.to(device).eval()

    # Plain greedy decoding, in place of the sampling and repetition penalty the model ships with.
    greedy = GenerationConfig(
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        repetition_penalty=1.0,
        eos_token_id=language_model.generation_config.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

    def questions():
        """Every question of the plans: its plan, its id and the conversation up to its answer."""
        for plan in (dataset[index] for index in range(len(dataset))):
            messages = format_conversation(plan)
            for number, answer in enumerate(range(1, len(messages), 2)):
                prompt = tokenizer.apply_chat_template(messages[:answer], tokenize=False, add_generation_prompt=True)
                yield plan, "%d-%02d" % (plan.seed, number), prompt

    evaluation = settings.run / "evaluation" / ("%s-%s" % (settings.split, update.name))
    evaluation.mkdir(parents=True, exist_ok=True)
    with open(evaluation / "predictions.jsonl", "w") as predictions:
        for batch in batched(questions(), settings.batch_size):
            plans, ids, prompts = zip(*batch)
            tokens = tokenizer(list(prompts), padding=True, padding_side="left", add_special_tokens=False, return_tensors="pt")
            elements = {layer_type: torch.from_numpy(np.concatenate([plan.elements[layer_type] for plan in plans])).to(device) for layer_type in layer_types}
            written = model.generate(tokens["input_ids"].to(device), tokens["attention_mask"].to(device), elements, greedy)
            for question_id, prediction in zip(ids, tokenizer.batch_decode(written, skip_special_tokens=True)):
                predictions.write(json.dumps({"id": question_id, "prediction": prediction.strip()}) + "\n")
    print("predictions written to %s" % (evaluation / "predictions.jsonl"))


if __name__ == "__main__":
    main()
