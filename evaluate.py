"""Reproducible tiny retrieval evaluation; not an LLM or general benchmark."""
import argparse
from pathlib import Path
import tempfile
from documind.store import Store
from documind.embeddings import get_embedder
CASES=[
 ("What is a mutex?",1),("Who should unlock a mutex?",1),
 ("What does a counting semaphore maintain?",2),("When does a thread acquire a permit?",2),
 ("What are conditions for deadlock?",3),("What is circular wait?",3),
 ("How is exclusive access protected?",1),("How are available permits tracked?",2),
 ("Why do threads wait indefinitely?",3)]
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--embedding",choices=["hash","semantic"],default="hash")
    args=p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        store=Store(Path(tmp)/"eval.db",get_embedder(args.embedding))
        store.ingest("os_notes.pdf",(Path(__file__).parent/"sample/os_notes.pdf").read_bytes())
        print("Embedding:",store.embed.name,"| questions:",len(CASES),"| single 3-page sample; not a benchmark")
        for mode in ["keyword","dense","hybrid"]:
            hit1=hit3=rr=0
            for q,page in CASES:
                hits=store.search(q,k=3,mode=mode)
                rank=next((i+1 for i,h in enumerate(hits) if h["page"]==page),None)
                hit1+=rank==1
                hit3+=rank is not None
                rr+=1/rank if rank else 0
            print(f"{mode:8} Hit@1={hit1/len(CASES):.3f} Hit@3={hit3/len(CASES):.3f} MRR@3={rr/len(CASES):.3f}")
if __name__=="__main__":
    main()
