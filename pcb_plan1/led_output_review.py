"""Use already-assigned LED symbol clusters for final output boxes only."""
import copy


def refine_led_output_boxes(before, assignments, origin):
    after = copy.deepcopy(before)
    changes = []
    for cid, component in before["components"].items():
        a, b, c, d = component["bbox"]
        if component["type"] != "led" or max(c - a, d - b) > 22:
            continue
        matches = [p["cluster"] for p in assignments if p["component"] == cid]
        if len(matches) != 1:
            continue
        cluster = matches[0]
        left, top, right, bottom = cluster["bbox"]
        width, height = right - left, bottom - top
        if not (12 <= width <= 120 and 12 <= height <= 120 and 2 <= cluster["members"] <= 12):
            continue
        centre = ((a + c) / 2, origin - (b + d) / 2)
        if not (left - 2 <= centre[0] <= right + 2 and top - 2 <= centre[1] <= bottom + 2):
            continue
        candidate = [left, origin - bottom, right, origin - top]
        if any(other != cid and not (
                candidate[2] < value["bbox"][0] - 2 or candidate[0] > value["bbox"][2] + 2 or
                candidate[3] < value["bbox"][1] - 2 or candidate[1] > value["bbox"][3] + 2)
               for other, value in before["components"].items()):
            continue
        after["components"][cid]["bbox"] = candidate
        changes.append({"component": cid, "before_bbox": component["bbox"],
                        "after_bbox": candidate, "cluster": cluster})
    return after, changes
