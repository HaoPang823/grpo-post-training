"""Memory: short-term (the turn list) vs long-term (a retrieved store), and how to keep it clean.

Short-term memory is just the conversation history the loop carries -- the previous project called that
"context management", and it is the same object.

Long-term memory is a store that OUTLIVES a task.  Four rules keep it from poisoning itself, and each one
exists because of a specific failure:

  1. WRITE ONLY FROM VERIFIED SUCCESS.  A fact extracted from a failed trajectory is a guess.  This is the
     single biggest source of pollution: one hallucinated "X works at Y" is retrieved forever after.
  2. STORE THE OBSERVATION TEXT, NOT THE MODEL'S PARAPHRASE.  Paraphrasing at write time compounds drift --
     by the third hop "Halden Merrow" has become "Harold Merrow" and the retrieval still looks confident.
  3. DEDUPLICATE ON (subject, relation, object).  Otherwise a fact seen twenty times crowds out twenty
     other facts when the store is capped.
  4. CAP AND EVICT (LRU).  An unbounded store monotonically increases retrieval noise; the cap is what makes
     "did memory help" a question with a stable answer.

Retrieval here is LEXICAL (token overlap), not embedding-based.  Stated plainly because it matters: this
machine has no network to fetch an embedding model, and the mechanism being tested -- does carrying facts
across tasks help -- does not depend on the retriever being dense.  A dense retriever is the upgrade, not
the experiment.
"""
import re

RELATIONS = [
    re.compile(r"^(?P<s>.+?) works at (?P<o>.+?)\.$"),
    re.compile(r"^(?P<s>.+?) is headquartered in (?P<o>.+?)\.$"),
    re.compile(r"^(?P<s>.+?) is located in (?P<o>.+?)\.$"),
]


def extract(observations):
    """Rule-based (subject, relation, object) extraction from observation text.

    Rule-based on purpose: the corpus uses three fixed templates, so the extraction is exact and the
    experiment measures MEMORY, not extraction quality.  With a general corpus this is where an LLM
    extractor would go -- and where a second source of pollution would come from.
    """
    facts = []
    for obs in observations:
        for piece in str(obs).split(" ; "):
            piece = piece.strip()
            for rx in RELATIONS:
                m = rx.match(piece)
                if m:
                    facts.append((m.group("s").strip(), rx.pattern.split(" ")[1],
                                  m.group("o").strip(), piece))
                    break
    return facts


def norm(s):
    return re.sub(r"\W+", " ", s.lower()).strip()


class LongTermMemory:
    def __init__(self, cap=200):
        self.cap = cap
        self.store = []          # ordered oldest -> newest, for LRU eviction

    def write(self, observations, task_succeeded):
        """Rule 1 in one line: nothing is written unless the task was verified correct."""
        if not task_succeeded:
            return 0
        added = 0
        for s, rel, o, text in extract(observations):
            key = (norm(s), rel, norm(o))
            self.store = [x for x in self.store if x[0] != key]     # rule 3: dedupe by moving to the end
            self.store.append((key, text))
            added += 1
        while len(self.store) > self.cap:                            # rule 4: cap + LRU
            self.store.pop(0)
        return added

    def retrieve(self, question, k=4):
        q = set(w for w in norm(question).split() if len(w) > 2)
        if not q:
            return []
        scored = []
        for i, (key, text) in enumerate(self.store):
            toks = set(norm(text).split())
            overlap = len(q & toks)
            if overlap:
                scored.append((overlap, i, text))
        scored.sort(key=lambda x: (-x[0], -x[1]))                    # ties -> most recent
        return [t for _s, _i, t in scored[:k]]

    def __len__(self):
        return len(self.store)


if __name__ == "__main__":
    obs = ["Halden Merrow works at Corvid Group. ; Corvid Group is headquartered in Yarrow76.",
           "Corvid Group is headquartered in Yarrow76."]
    m = LongTermMemory(cap=10)
    print("failed task writes:", m.write(obs, task_succeeded=False), "(must be 0)")
    print("successful task writes:", m.write(obs, task_succeeded=True), "(dedupe -> 2)")
    print("store size:", len(m))
    print("retrieve('Which city is Corvid Group headquartered in?') ->", m.retrieve("Which city is Corvid Group headquartered in?"))
