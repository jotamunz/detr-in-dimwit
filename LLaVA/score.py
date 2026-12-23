"""Scores the predictions ``evaluate.py`` wrote to the questions of a split, in ``predictions.jsonl``.
Every prediction is a sentence, read into a value of its question's answer type and compared with the
dataset's answer. It writes ``predictions.jsonl`` again with every question of the split, its ``id``, the ``prediction``
and the value ``parsed`` from it, ``null`` where there is none; and beside it ``scores.json``, the scores
overall and per family, operation, frame, number of relations and answer type, each family beside a
majority baseline that gives the family's most common answer without looking at the plan.

    uv run score.py ../results/runs/<encoder run>/llava/<run family>/lora/<run name>/evaluation/test-<update>

With ``--self-check`` it scores nothing and instead reads the dataset's own answer sentences, which must
each give back their answer: one that does not is a fault of the reading, not of a model. Every one
misread goes to ``self-check-<split>.jsonl``, in the folder it runs in.

    uv run score.py --self-check
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

from train_lora import DATASET_QA

CLASSES = {
    "outside wall": ["outside wall", "exterior wall", "external wall", "perimeter wall"],
    "inside wall": ["inside wall", "interior wall", "internal wall", "partition wall", "dividing wall"],
    "door": ["door", "interior door", "internal door", "doorway"],
    "outside door": ["outside door", "entrance", "entry door", "front door", "main entrance", "main door", "entryway"],
    "window": ["window", "outer window"],
    "room": ["room"],
    "living": ["living room", "living area"],
    "kitchen": ["kitchen"],
    "bedroom": ["bedroom"],
    "bathroom": ["bathroom"],
    "storage": ["storage room", "storeroom"],
    "balcony": ["balcony", "balconies"],
    "bed": ["bed"],
    "nightstand": ["nightstand", "bedside table"],
    "wardrobe": ["wardrobe", "closet"],
    "desk": ["desk"],
    "sofa": ["sofa", "couch"],
    "armchair": ["armchair"],
    "coffee table": ["coffee table"],
    "tv": ["tv", "television"],
    "dining": ["dining table"],
    "bistro": ["bistro table", "small table"],
    "counter": ["counter", "kitchen counter"],
    "sink": ["sink"],
    "hob": ["hob", "stove", "cooktop"],
    "fridge": ["fridge", "refrigerator"],
    "toilet": ["toilet"],
    "basin": ["washbasin", "basin"],
    "bathtub": ["bathtub", "bath"],
    "shower": ["shower"],
    "washer": ["washing machine", "washer"],
    "shelves": ["shelf unit", "set of shelves", "shelves"],
    "plant": ["plant", "potted plant"],
}
"""Each class key with the forms sentences call it by, singular or with ``s`` or ``es``"""
ROOMS = ["living", "kitchen", "bedroom", "bathroom", "storage"]
FURNITURE = list(CLASSES)[list(CLASSES).index("bed"):]
SIDES = ["top", "bottom", "left", "right"]
"""The facades, and the halves of the plan"""
QUARTERS = ["top left", "top right", "bottom left", "bottom right"]
DIRECTIONS = ["horizontal", "vertical"]

ANSWER_WORDS = {"yes": True, "no": False}
SHAPES = {"taller than it is wide": True, "wider than it is tall": False}
SHAPE_FAMILIES = ["plan_shape", "unique_room_shape"]
NONE_COUNTED = re.compile(r"^no |^there are no |\bhas no |\bhave no |^none of the |^every .* has at least one ")
ONE_COUNTED = re.compile(r"\ba single\b")
DIFFERENCE_FAMILIES = ["difference_openings_in_plan"]
DIFFERENCE = re.compile(r"(\d+) (more|fewer) (.*?) than ")
DIFFERENCE_SIGNS = {"more": 1, "fewer": -1}
SAME = re.compile(r"\bas many\b")
MORE = re.compile(r"\bmore (.*?) than\b")
LARGER = re.compile(r"^(.*?) is larger than\b")
POSITIONS = {"above": "above", "below": "below", "to the left of": "left", "to the right of": "right"}
POSITION_OPTIONS = [{"above", "below"}, {"left", "right"}]
TURNED_ROUND = {"above": "below", "below": "above", "left": "right", "right": "left"}
MIDDLE = "near the middle"

LISTS = {
    "list_adjacent_rooms": ("rooms", r"shares a wall with (.*)", r"shares no wall"),
    "list_rooms_on_facade": ("rooms", r"^(.*?) lies? along", r"^no room "),
    "list_rooms_with_balcony": ("rooms", r"^(.*?) ha(?:s|ve) a ", r"^no room "),
    "list_furniture_in_unique_room": ("furniture", r" has (.*)", r" has no furniture"),
    "list_facades_for_unique_room": ("sides", r"lies along (.*?)(?: only)?$", None),
    "most_windows_on_facade": ("sides", r"^(.*?) (?:has|share) the most", r" on any facade"),
    "most_opening_in_region": ("quarters", r"^(.*?) (?:has|share) the most", r" in any quarter"),
}
"""For each list family: the kind of its items, where the sentence lists them, and how it says there are none"""
ITEMS = {"rooms": ROOMS, "furniture": FURNITURE, "sides": SIDES, "quarters": QUARTERS}
EVERY_ONE = re.compile(r"^every .* has the same number")
"""A superlative that every facade or quarter shares"""

FORMS = {form: key for key, forms in CLASSES.items() for form in forms}
CLASS_MENTION = re.compile(r"\b(%s)(?:e?s)?\b" % "|".join(re.escape(form) for form in sorted(FORMS, key=len, reverse=True)))
SIDE_WORD = re.compile(r"\b(%s)\b" % "|".join(SIDES))
QUARTER = re.compile(r"\b(top|bottom) (left|right)\b")
DIRECTION = re.compile(r"\b(%s)\b" % "|".join(DIRECTIONS))
ANSWER_WORD = re.compile(r"(%s)\b" % "|".join(ANSWER_WORDS))
POSITION = re.compile(r"^(.*?)\b(%s)\b" % "|".join(POSITIONS))


def normalise(sentence):
    return " ".join(sentence.lower().split()).removesuffix(".")


def classes_in(text):
    """The class keys ``text`` names, in its order."""
    return [FORMS[mention.group(1)] for mention in CLASS_MENTION.finditer(text)]


def region_in(text):
    """The quarter, or else the half or side, that the first side words of ``text`` name."""
    words = SIDE_WORD.findall(text)
    quarter = " ".join(words[:2])
    return quarter if quarter in QUARTERS else words[0] if words else None


def read(sentence, question):
    """The value ``sentence`` gives as the answer to ``question``, or None where it gives none."""
    text = normalise(sentence)
    family = question["family"]
    answer_type = question["answer_type"]
    reference = question["reference"]
    named_in_question = list(dict.fromkeys(classes_in(normalise(question["question"]))))

    if answer_type == "bool":
        if family in SHAPE_FAMILIES:
            shapes = [value for phrase, value in SHAPES.items() if phrase in text]
            if shapes:
                return shapes[0]
        answer_word = ANSWER_WORD.match(text)
        return ANSWER_WORDS[answer_word.group(1)] if answer_word else None

    if answer_type == "number":
        if family in DIFFERENCE_FAMILIES:
            if SAME.search(text):
                return 0
            difference = DIFFERENCE.search(text)
            if difference is None:
                return None
            count, direction, outnumbering = difference.groups()
            value = int(count) * DIFFERENCE_SIGNS[direction]
            named_first = classes_in(outnumbering)
            return -value if named_first and named_first[0] == named_in_question[1] else value
        number = re.search(r"\b\d+\b", text)
        if number:
            return int(number.group())
        if NONE_COUNTED.search(text):
            return 0
        if ONE_COUNTED.search(text):
            return 1
        return None

    if answer_type == "choice":
        options = reference["options"]
        if set(options) in POSITION_OPTIONS:
            position = POSITION.search(text)
            if position is None:
                return None
            picked = POSITIONS[position.group(2)]
            subject = classes_in(position.group(1))
            return TURNED_ROUND[picked] if subject and subject[0] == named_in_question[1] else picked
        if SAME.search(text):
            return "same"
        compared = MORE.search(text) or LARGER.search(text)
        if compared is None:
            return None
        winner = compared.group(1)
        contenders = [option for option in options if option != "same"]
        if all(option in CLASSES for option in contenders):
            mentioned = classes_in(winner)
        elif all(option in DIRECTIONS for option in contenders):
            mentioned = DIRECTION.findall(winner)
        elif all(option in SIDES + QUARTERS for option in contenders):
            mentioned = [region_in(winner)]
        else:
            raise ValueError("no way to read the options %s of %s" % (options, family))
        return mentioned[0] if mentioned else None

    if answer_type == "list":
        kind, listed, none_listed = LISTS[family]
        if none_listed and re.search(none_listed, text):
            return []
        if EVERY_ONE.search(text):
            return list(ITEMS[kind])
        part = re.search(listed, text)
        if part is None:
            return None
        if kind == "sides":
            items = SIDE_WORD.findall(part.group(1))
        elif kind == "quarters":
            items = [" ".join(words) for words in QUARTER.findall(part.group(1))]
        else:
            items = []
            for item in re.split(r",\s*|\s+and\s+", part.group(1)):
                keys = [key for key in classes_in(item) if key in ITEMS[kind]]
                if not keys:
                    continue
                count = re.match(r"(\d+) ", item)
                if item.startswith("both "):
                    items += [keys[0]] * 2
                elif count:
                    items += [keys[0]] * int(count.group(1))
                elif item.startswith("all the "):
                    # The sentence does not say how many; at least one, so that it is never read as none.
                    items += [keys[0]] * max(reference.count(keys[0]), 1)
                else:
                    items.append(keys[0])
        return items or None

    if answer_type == "location":
        location = {}
        facade = re.search(r" is on (.*?) and lies", text)
        facade_side = SIDE_WORD.search(facade.group(1)) if facade else None
        if facade_side:
            location["facade"] = facade_side.group(1)
        region = re.search(r" (?:is|lies) in (.*)", text)
        region_named = region_in(region.group(1)) if region else None
        if MIDDLE in text:
            location["region"] = "middle"
        elif region_named:
            location["region"] = region_named
        return location or None

    raise ValueError("unknown answer type %s of %s" % (answer_type, family))


def measure(question, value):
    """Whether ``value`` answers ``question`` correctly, with the measures of its answer type."""
    answer_type = question["answer_type"]
    reference = question["reference"]
    parsed = value is not None
    if answer_type in ("bool", "number"):
        error = {"error": abs(value - reference)} if parsed and answer_type == "number" else {}
        return {"correct": parsed and value == reference, **error}
    if answer_type == "choice":
        return {"correct": value == reference["correct"], "off_options": parsed and value not in reference["options"]}
    if answer_type == "list":
        if not parsed:
            return {"correct": False}
        overlap = sum((Counter(value) & Counter(reference)).values())
        return {
            "correct": Counter(value) == Counter(reference),
            "precision": overlap / len(value) if value else float(not reference),
            "recall": overlap / len(reference) if reference else float(not value),
            "f1": 2 * overlap / (len(value) + len(reference)) if value or reference else 1.0,
        }
    if answer_type == "location":
        parts = {part: parsed and value.get(part) == reference[part] for part in reference}
        return {"correct": all(parts.values()), "parts": parts}
    raise ValueError("unknown answer type %s of %s" % (answer_type, question["family"]))


def majority_key(question):
    """The group of questions the majority baseline answers alike, and the answer it counts."""
    reference = question["reference"]
    if question["answer_type"] == "choice":
        return frozenset(reference["options"]), reference["correct"]
    if question["answer_type"] == "list":
        return None, tuple(sorted(reference))
    if question["answer_type"] == "location":
        return None, tuple(sorted(reference.items()))
    return None, reference


def main():
    arguments = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    arguments.add_argument("evaluation", type=Path, nargs="?", help="the folder of evaluate.py's predictions.jsonl")
    arguments.add_argument("--split", default="test")
    arguments.add_argument("--self-check", action="store_true", help="only read the dataset's own answer sentences, to check the reading")
    settings = arguments.parse_args()
    if not settings.evaluation and not settings.self_check:
        arguments.error("give the evaluation folder, or --self-check")

    snapshot = Path(snapshot_download(DATASET_QA, repo_type="dataset", allow_patterns="data/%s-*.parquet" % settings.split))
    shards = sorted(snapshot.glob("data/%s-*.parquet" % settings.split))
    plans = pa.concat_tables(pq.read_table(shard, columns=["id", "conversations", "questions"]) for shard in shards).to_pylist()
    questions = [
        {
            **question,
            "id": "%s-%02d" % (plan["id"], number),
            "reference": json.loads(question["answer"]),
            "sentence": plan["conversations"][2 * number + 1]["value"],
        }
        for plan in plans
        for number, question in enumerate(plan["questions"])
    ]

    if settings.self_check:
        readings = [(question, read(question["sentence"], question)) for question in questions]
        misread = [(question, value) for question, value in readings if not measure(question, value)["correct"]]
        print("%d of %d reference sentences misread" % (len(misread), len(questions)))
        if misread:
            with open("self-check-%s.jsonl" % settings.split, "w") as lines:
                for question, value in misread:
                    lines.write(json.dumps({"id": question["id"], "family": question["family"], "sentence": question["sentence"], "answer": question["answer"], "parsed": value}) + "\n")
            print("written to self-check-%s.jsonl" % settings.split)
        return

    with open(settings.evaluation / "predictions.jsonl") as lines:
        predictions = {line["id"]: line["prediction"] for line in map(json.loads, lines)}

    scored = []
    with open(settings.evaluation / "predictions.jsonl", "w") as lines:
        for question in questions:
            prediction = predictions.get(question["id"])
            value = None if prediction is None else read(prediction, question)
            lines.write(json.dumps({"id": question["id"], "prediction": prediction, "parsed": value}) + "\n")
            scored.append({**question, "parsed": value is not None, **measure(question, value)})

    answers_per_group = defaultdict(Counter)
    for question in scored:
        group, answer = majority_key(question)
        answers_per_group[question["family"], group][answer] += 1
    for question in scored:
        group, answer = majority_key(question)
        question["majority"] = answer == answers_per_group[question["family"], group].most_common(1)[0][0]

    def mean(values):
        values = list(values)
        return sum(values) / len(values) if values else None

    def grouped(labels):
        groups = defaultdict(list)
        for question in scored:
            for label in labels(question):
                groups[label].append(question)
        return dict(sorted(groups.items()))

    def accuracy(group):
        return {"questions": len(group), "accuracy": mean(question["correct"] for question in group)}

    def family_scores(group):
        answer_type = group[0]["answer_type"]
        parsed = [question for question in group if question["parsed"]]
        if answer_type == "number":
            measures = {"mean_absolute_error": mean(question["error"] for question in parsed)}
        elif answer_type == "list":
            measures = {"f1": mean(question["f1"] for question in parsed)}
        elif answer_type == "location":
            measures = {"parts": {part: mean(question["parts"][part] for question in group) for part in group[0]["parts"]}}
        elif answer_type == "choice":
            measures = {"off_options": mean(question["off_options"] for question in group)}
        else:
            measures = {}
        return {
            **accuracy(group),
            "majority": mean(question["majority"] for question in group),
            "unparsable": mean(not question["parsed"] for question in group),
            **measures,
        }

    families = {family: family_scores(group) for family, group in grouped(lambda question: [question["family"]]).items()}
    scores = {
        "overall": {**accuracy(scored), "unparsable": mean(not question["parsed"] for question in scored)},
        "macro_accuracy": mean(family["accuracy"] for family in families.values()),
        "macro_majority": mean(family["majority"] for family in families.values()),
        "families": families,
        "operations": {label: accuracy(group) for label, group in grouped(lambda question: question["operations"]).items()},
        "frames": {label: accuracy(group) for label, group in grouped(lambda question: question["frame"]).items()},
        "relations": {label: accuracy(group) for label, group in grouped(lambda question: [question["relations"]]).items()},
        "answer_types": {label: accuracy(group) for label, group in grouped(lambda question: [question["answer_type"]]).items()},
    }
    (settings.evaluation / "scores.json").write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
