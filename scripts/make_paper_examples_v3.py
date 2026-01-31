import json, pathlib

def load_jsonl(p):
    out=[]
    with open(p,'r',encoding='utf-8') as f:
        for line in f:
            line=line.strip()
            if line:
                out.append(json.loads(line))
    return out

def get_metric(rec, key, default=0.0):
    m = rec.get("metrics") or {}
    v = m.get(key, default)
    try:
        return float(v)
    except Exception:
        return default

base = pathlib.Path("data/outputs/eval_hybrid/per_q_results.jsonl")
rer  = pathlib.Path("data/outputs/eval_rerank_c20/per_q_results.jsonl")

A = load_jsonl(base)
B = load_jsonl(rer)
assert len(A)==len(B), (len(A), len(B))

improved_p1=[]
worsened_p1=[]
still_bad_e10=[]
rerank_changed_ids=[]

for a,b in zip(A,B):
    q = a.get("question","")
    qid = a.get("qid","")

    a_p1 = get_metric(a, "precision@1")
    b_p1 = get_metric(b, "precision@1")

    a_e10 = get_metric(a, "evidence_hit@10")
    b_e10 = get_metric(b, "evidence_hit@10")

    # treat precision@1 > 0 as a hit@1 (binary)
    a_hit1 = (a_p1 > 0)
    b_hit1 = (b_p1 > 0)

    if (not a_hit1) and b_hit1:
        improved_p1.append((qid,q,a,b))
    if a_hit1 and (not b_hit1):
        worsened_p1.append((qid,q,a,b))
    if (b_e10 <= 0):
        still_bad_e10.append((qid,q,a,b))

    if a.get("retrieved_ids") != b.get("retrieved_ids"):
        rerank_changed_ids.append((qid,q,a.get("retrieved_ids",[]),b.get("retrieved_ids",[])))

print("P@1 improved (miss->hit):", len(improved_p1))
print("P@1 worsened (hit->miss):", len(worsened_p1))
print("Still bad evidence_hit@10 (==0):", len(still_bad_e10))
print("Rerank changed retrieved_ids:", len(rerank_changed_ids))

pathlib.Path("paper_examples").mkdir(exist_ok=True)

with open("paper_examples/p1_improved_top10.json","w",encoding="utf-8") as f:
    json.dump([x[2] for x in improved_p1[:10]], f, indent=2, ensure_ascii=False)

with open("paper_examples/p1_worsened_top10.json","w",encoding="utf-8") as f:
    json.dump([x[2] for x in worsened_p1[:10]], f, indent=2, ensure_ascii=False)

with open("paper_examples/e10_still_bad_top10.json","w",encoding="utf-8") as f:
    json.dump([x[2] for x in still_bad_e10[:10]], f, indent=2, ensure_ascii=False)

with open("paper_examples/rerank_changed_ids_top10.json","w",encoding="utf-8") as f:
    json.dump([{"qid":x[0],"question":x[1],"base_ids":x[2],"rerank_ids":x[3]} for x in rerank_changed_ids[:10]],
              f, indent=2, ensure_ascii=False)

print("Wrote paper_examples/*.json (improved/worsened/still_bad/changed_ids)")
