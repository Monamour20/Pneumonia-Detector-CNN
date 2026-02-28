import json, os
data = ["NORMAL", "PNEUMONIA"]
with open(os.path.join(os.path.dirname(__file__), "label_map.json"), "w") as f:
    json.dump(data, f)
print("Wrote label_map.json")