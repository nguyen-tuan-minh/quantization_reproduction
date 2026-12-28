"""VMMU generic answer extraction and scoring, following vytuongdang/VMMU at af08075."""

import re
from collections import defaultdict
from statistics import mean


def doc_to_visual(doc):
    return [doc["image"].convert("RGB")]


def extract_answer(text, multiple_question):
    if not text:
        return None
    answers = re.findall(r"\{([^}]*)\}", text)
    if multiple_question is False:
        answers = [answer for answer in answers if len(answer.strip()) == 1]
    return answers[-1].strip() if answers else None


def normalize_answer(answer):
    return re.sub(r"[,\s.\-()\[\]]+", "", answer).upper()


def process_results(doc, results):
    prediction = extract_answer(results[0], doc.get("multiple_question"))
    extracted = prediction is not None
    correct = extracted and normalize_answer(prediction) == normalize_answer(str(doc["ground_truth"]))
    return {
        "vmmu_accuracy": int(correct),
        "vmmu_extraction_rate": int(extracted),
        "vmmu_macro_accuracy": {"subject": doc["subject"], "correct": int(correct), "extracted": int(extracted)},
    }


def macro_accuracy(items):
    """Weight each represented subject equally, including on limited runs."""
    by_subject = defaultdict(list)
    for item in items:
        by_subject[item["subject"]].append(item)

    accuracies = []
    for subject, rows in sorted(by_subject.items()):
        accuracy = mean(row["correct"] for row in rows)
        extraction = mean(row["extracted"] for row in rows)
        print(f"{subject} (n={len(rows)}): accuracy {accuracy:.2%}, extraction {extraction:.2%}")
        accuracies.append(accuracy)
    return mean(accuracies)
