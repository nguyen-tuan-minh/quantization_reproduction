from lmms_eval.tasks.vmmu.utils import macro_accuracy, process_results


def test_vmmu_answer_format():
    doc = {"subject": "Math", "ground_truth": "C", "multiple_question": False}
    for text, extracted, correct in [
        ("C", 0, 0),
        ("{Z}", 1, 0),
        ("{A} rồi { c } và {12}", 1, 1),
        ("{AC}", 0, 0),
    ]:
        scores = process_results(doc, [text])
        assert scores["vmmu_extraction_rate"] == extracted
        assert scores["vmmu_accuracy"] == correct

    doc.update(ground_truth="AC", multiple_question=True)
    assert process_results(doc, ["{a, c}"])["vmmu_accuracy"] == 1
    assert process_results(doc, ["{C,A}"])["vmmu_accuracy"] == 0


def test_vmmu_equal_subject_weights():
    items = []
    for subject, text in [("Math", "{A}"), ("Math", "{A}"), ("Physics", "A")]:
        doc = {"subject": subject, "ground_truth": "A", "multiple_question": False}
        items.append(process_results(doc, [text])["vmmu_macro_accuracy"])
    assert macro_accuracy(items) == 0.5
