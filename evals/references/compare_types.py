"""Matched-pool development comparison using short controlled captions and hand-set answers."""
from time import perf_counter
from biology_expert.retrieval.textbook_figures import rank_evidence_figures

# Order deliberately includes lexical distractors. All questions see the identical pool in both runs.
POOL = [
    "Diagram of stomata during opening, with guard cell boundary marked.",
    "Graph of stomata during opening, with aperture on the x-axis and time on the y-axis.",
    "Micrograph of stomata during opening, with guard cell boundary visible.",
    "Graph of stomata during opening: x-axis: time, y-axis: aperture.",
    "Diagram of water transport: arrow from root to leaf.",
    "Diagram of water transport: arrow from leaf to root.",
    "Pupa and adult butterfly in separate photographs.",
    "Time-lapse sequence of butterfly metamorphosis: pupa then adult.",
    "Lung during exhalation, frontal view.",
    "Micrograph of the lung during inhalation, lateral view with airway boundary.",
]
CASES = [
    ("pore boundary", "micrograph", dict(subject="stomata", boundary="guard cell boundary"), "opening", {2}),
    ("aperture over time", "curve", dict(subject="stomata", x_axis="time", y_axis="aperture", phase="opening"), "opening", {3}),
    ("water ascends", "direction", dict(subject="water", origin="root", destination="leaf"), "transport", {4}),
    ("adult emergence", "sequence", dict(subject="butterfly", before="pupa", after="adult"), "metamorphosis", {7}),
    ("unpictured destination", "direction", dict(subject="water", origin="root", destination="fruit"), "transport", set()),
    ("opposite stage order", "sequence", dict(subject="butterfly", before="adult", after="pupa"), "metamorphosis", set()),
    ("wrong anatomical plane", "micrograph", dict(subject="lung", boundary="airway boundary"), "inhalation", set()),
    ("opposite phase", "curve", dict(subject="stomata", x_axis="time", y_axis="aperture", phase="closure"), "closure", set()),
]


def compare():
    figures = [dict(figure_id=i, caption=s, alt_text="") for i, s in enumerate(POOL)]
    output = []
    for name, kind, slots, label, gold in CASES:
        view = "frontal" if name == "wrong anatomical plane" else ""
        need = dict(kind=kind, slots=slots, view=view)
        phase = ("phase", label, " ".join([kind, *slots.values(), view]))
        row = {"name": name, "gold": sorted(gold)}
        for variant, question in (("baseline", None), ("typed", need)):
            start = perf_counter()
            ranked = rank_evidence_figures(phase, [phase], {"design": view}, figures, set(), question)
            row[variant] = [r["figure_id"] for r in ranked]
            row[variant + "_ms"] = round(1000 * (perf_counter() - start), 3)
        output.append(row)
    return output


if __name__ == "__main__":
    import json
    print(json.dumps(compare(), indent=2))
