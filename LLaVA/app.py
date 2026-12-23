"""A conversation about a floor plan of the validation set with a trained Record-LLaVA model, which reads
the plan as d2g did: its patches, and the nodes and relationships of the record d2g predicted. The first
question brings the plan into the prompt; every answer is written from the whole conversation so far.

    uv run --group webapp app.py
"""

import io
import json
from dataclasses import replace
from pathlib import Path

import gradio as gr
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from collator import ENTITY_NAMES, PLACEHOLDERS, ROLES, format_conversation
from dataset import PlanConversations
from model import LLaVA

RUN = Path("../results/runs/furnished-d2g-walls-first-by-kind-frozen-seed0-200k/llava/Qwen2.5-0.5B-Instruct/lora/furnished-lora-patches-nodes-relationships/3124")
DATASET = "jotamunz/synthetic-floorplans-furnished-qa"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(RUN / "projector.pt", map_location="cpu")
    layer_types = list(checkpoint["projectors"])
    embeddings = Path(json.loads((RUN.parent / "metadata.json").read_text())["embeddings"])

    tokenizer = AutoTokenizer.from_pretrained(checkpoint["language_model"])
    pretrained = AutoModelForCausalLM.from_pretrained(checkpoint["language_model"], dtype=torch.bfloat16)
    language_model = PeftModel.from_pretrained(pretrained, RUN).merge_and_unload()
    plans = PlanConversations("val", embeddings, DATASET, layer_types)
    placeholders = {layer_type: tokenizer.convert_tokens_to_ids(PLACEHOLDERS[layer_type]) for layer_type in layer_types}
    model = LLaVA(language_model, placeholders, element_embedding=plans[0].elements[layer_types[0]].shape[-1])
    for layer_type, projector in checkpoint["projectors"].items():
        model.projectors[layer_type].load_state_dict(projector)
    model.to(device).eval()

    greedy = GenerationConfig(
        max_new_tokens=80,
        do_sample=False,
        repetition_penalty=1.0,
        eos_token_id=language_model.generation_config.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

    seeds = plans.seeds.tolist()
    snapshot = Path(snapshot_download(DATASET, repo_type="dataset", allow_patterns="data/val-*.parquet"))
    drawings = pa.concat_tables(pq.read_table(shard, columns=["image"]) for shard in sorted(snapshot.glob("data/val-*.parquet")))["image"]
    with open(embeddings / "val" / "predicted_records.jsonl") as lines:
        records = [json.loads(line) for line in lines]
    if [record["seed"] for record in records] != seeds:
        raise ValueError("the predicted records in %s don't match the plans" % embeddings)

    plan_entrance = "<image>\n<record>\n"

    def shown(plan):
        return [{"role": ROLES[turn["from"]], "content": turn["value"].removeprefix(plan_entrance)} for turn in plan.conversation]

    def select(seed):
        index = seeds.index(seed)
        record = records[index]

        def named(layer_type, number):
            return "%s%d" % (ENTITY_NAMES[layer_type], number)

        nodes = [
            [named("nodes", number), node["class"], " ".join("(%g, %g)" % tuple(point) for point in node.get("points", []))]
            for number, node in enumerate(record["nodes"])
        ]
        relationships = [
            [named("relationships", number), named("nodes", relationship["nodes"][0]), relationship["type"], named("nodes", relationship["nodes"][1])]
            for number, relationship in enumerate(record["relationships"])
        ]
        drawing = Image.open(io.BytesIO(drawings[index]["bytes"].as_py()))
        plan = replace(plans[index], conversation=[])
        return drawing, nodes, relationships, plan, shown(plan)

    def ask(question, plan):
        turn = question if plan.conversation else plan_entrance + question
        plan = replace(plan, conversation=plan.conversation + [{"from": "human", "value": turn}])
        prompt = tokenizer.apply_chat_template(format_conversation(plan), tokenize=False, add_generation_prompt=True)
        tokens = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        elements = {layer_type: torch.from_numpy(rows).to(device) for layer_type, rows in plan.elements.items()}
        written = model.generate(tokens["input_ids"].to(device), tokens["attention_mask"].to(device), elements, greedy)
        answer = tokenizer.decode(written[0], skip_special_tokens=True).strip()
        plan = replace(plan, conversation=plan.conversation + [{"from": "gpt", "value": answer}])
        return "", plan, shown(plan)

    with gr.Blocks(title="Record-LLaVA") as app:
        plan = gr.State()
        with gr.Row():
            with gr.Column():
                seed = gr.Dropdown(seeds, value=seeds[0], label="Plan", filterable=True)
                drawing = gr.Image(label="Drawing", interactive=False)
            with gr.Column():
                chat = gr.Chatbot(label="Conversation")
                question = gr.Textbox(label="Question", placeholder="Ask about the plan and press Enter")
        with gr.Row():
            nodes = gr.Dataframe(headers=["node", "class", "points"], label="Predicted nodes", interactive=False)
            relationships = gr.Dataframe(headers=["relationship", "from", "type", "to"], label="Predicted relationships", interactive=False)

        app.load(select, seed, [drawing, nodes, relationships, plan, chat])
        seed.change(select, seed, [drawing, nodes, relationships, plan, chat])
        chat.clear(lambda plan: replace(plan, conversation=[]), plan, plan)
        question.submit(ask, [question, plan], [question, plan, chat])
    app.launch()


if __name__ == "__main__":
    main()
