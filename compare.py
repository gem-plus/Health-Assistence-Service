import json, os

colab = json.load(open("colab_predictions.json"))
svc = {}
for line in open("service_predictions.jsonl"):
    line = line.strip()
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    name = os.path.basename(r.get("filename") or r.get("file"))
    cls = r.get("predicted_class") or r.get("predicted") or r.get("top_class") or r.get("class")
    svc[name] = (cls, r["probabilities"])

mismatches, max_diff = 0, 0.0
for name, c in colab.items():
    if name not in svc:
        print("MISSING in service output:", name)
        continue
    s_cls, s_probs = svc[name]
    diff = max(abs(c["probabilities"][k] - s_probs[k]) for k in c["probabilities"])
    max_diff = max(max_diff, diff)
    if s_cls != c["predicted_class"]:
        mismatches += 1
        print(f"CLASS MISMATCH {name}: colab={c['predicted_class']} service={s_cls}")

print(f"\n{len(colab)} images | class mismatches: {mismatches} | max prob diff: {max_diff:.4f}")