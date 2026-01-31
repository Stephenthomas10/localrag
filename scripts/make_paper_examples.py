import json, pathlib

def load_jsonl(p):
    out=[]
    with open(p,'r',encoding='utf-8') as f:
        for line in f:
            line=line.strip()
            if line:
                out.append(json.loads(line))
    return out

base = pathlib.Path("data/outputs/eval_hybrid/per_q_results.jsonl")
rer  = pathlib.Path("data/outputs/eval_rerank_c20/per_q_results.jsonl")

A = load_jsonl(base)
B = load_jsonl(rer)
assert len(A)==len(B), (len(A), len(B))

improved=[]
still_bad=[]
for a,b in zip(A,B):
    q = a.get("question") or a.get("query") or ""
    a_hit = a.get("hit@1") or a.get("hit_at_1") or a.get("correct@1") or 0
    b_hit = b.get("hit@1") or b.get("hit_at_1") or b.get("correct@1") or 0
    a_e10 = a.get("evidence_hit@10") or a.get("groundedness") or a.get("evidence_hit_at_10") or 0
    b_e10 = b.get("evidence_hit@10") or b.get("groundedness") or b.get("evidence_hit_at_10") or 0

    if (not a_hit) and b_hit:
        improved.append((q,a_e10,b_e10,a,b))
    if (not b_e10):
        still_bad.append((q,a_e10,b_e10,a,b))

print("Improved (miss->hit@1):", len(improved))
print("Still bad (no evidence_hit@10):", len(still_bad))

pathlib.Path("paper_examples").mkdir(exist_ok=True)
with open("paper_examples/improved_top5.json","w",encoding="utf-8") as f:
    json.dump([x[3] for x in improved[:5]], f, indent=2, ensure_ascii=False)
with open("paper_examples/still_bad_top5.json","w",encoding="utf-8") as f:
    json.dump([x[3] for x in still_bad[:5]], f, indent=2, ensure_ascii=False)

print("Wrote: paper_examples/improved_top5.json and paper_examples/still_bad_top5.json")
