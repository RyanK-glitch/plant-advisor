import re

SUPPORTED_CROPS = ("maize", "potato", "rice", "wheat")


def parse_prediction(label):
    # The datasets name the same class in slightly different ways (corn vs maize, the crop name
    # repeated, rice "blast" vs "leaf_blast"). This boils them all down to the one key the rule
    # engine and knowledge base use.
    parts = [part for part in re.split(r"_+", label.lower().strip()) if part]
    original_crop = parts.pop(0)
    crop = "maize" if original_crop == "corn" else original_crop

    while parts and parts[0] in {original_crop, crop}:
        parts.pop(0)

    condition = "_".join(parts)
    if crop == "rice" and condition in {"blast", "rice_blast"}:
        condition = "leaf_blast"

    return crop, f"{crop}_{condition}"
