"""Interpret the leading descriptor without altering its predicted probability."""
import numpy as np


def agreement(labels, leading, parts):
    """Compare ranks within each ensemble, before the blend's calibration."""
    if not parts or len(parts) != 4:
        return None
    choices = {name: labels[int(np.argmax(row))] for name, row in parts.items()}
    return {"label": labels[leading], "first_choices": choices,
            "votes": sum(choice == labels[leading] for choice in choices.values())}


def explain(in_training, similarity, support, probability):
    if in_training:
        context = "The model trained on this structure. Its prediction is not an independent check."
    elif similarity < 0.5:
        context = "No close training example was found. Treat the predicted smells as tentative."
    elif similarity < 0.7:
        context = "The model saw somewhat similar structures. Use the predicted smells as a starting point."
    else:
        context = "The model saw a close structural match. Similar molecules can still smell different."
    if support is None:
        return context + " Four-model agreement is unavailable for this predictor."
    votes = support["votes"]
    label = support["label"]
    if votes == 4:
        choice = f'All four models rank “{label}” first.'
    elif votes == 0:
        choice = f'No individual model ranks the blend’s top descriptor “{label}” first.'
    else:
        choice = f'{votes} of 4 models rank “{label}” first.'
    if probability < 0.5:
        guidance = "Even the highest predicted probability is below 50%."
    elif votes <= 2:
        guidance = "There is no majority for this descriptor. Check the alternatives."
    else:
        guidance = "Agreement on the top smell does not guarantee a match."
    return f"{context} {choice} {guidance}"
