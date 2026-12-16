"""Synthetic patient intake RAG: metadata-filtered BM25 + evidence-grounded generation."""
from dataclasses import dataclass, asdict
from collections import Counter
import math, re

@dataclass(frozen=True)
class Chunk:
    id: str
    case: str
    source: str
    date: str
    field: str
    value: str
    text: str

# Entirely fictional, deliberately incomplete/conflicting.
RECORDS = [
    Chunk("A1","A","Fictional pathology note","2026-10-02","diagnosis","Breast cancer","Pathology note records diagnosis: breast cancer."),
    Chunk("A2","A","Fictional oncology consult","2026-10-05","stage","Stage II","Oncology consultation documents stage II."),
    Chunk("A3","A","Fictional medication reconciliation","2026-10-06","treatment","Not yet started","Medication reconciliation records cancer treatment not yet started."),
    Chunk("A4","A","Fictional referral note","2026-10-07","goal","Understand treatment options","Referral note: patient wants to understand treatment options before next appointment."),
    Chunk("A5","A","Fictional referral note","2026-10-07","stage","Stage III","Referral note lists stage III; this differs from the oncology consultation."),
    Chunk("B1","B","Fictional pathology note","2026-11-01","diagnosis","Lung cancer","Pathology note records diagnosis: lung cancer."),
    Chunk("B2","B","Fictional oncology consult","2026-11-03","stage","Stage IV","Oncology consultation documents stage IV."),
    Chunk("B3","B","Fictional laboratory note","2026-11-04","biomarkers","Report pending","Biomarker testing report pending; no result is documented."),
    Chunk("B4","B","Fictional referral note","2026-11-05","goal","Prepare questions for oncologist","Patient wants to prepare questions for oncologist."),
    Chunk("B5","B","Fictional treatment history","2026-11-06","treatment","Prior treatment documented; details unavailable","Prior cancer treatment documented; details unavailable."),
]
QUERIES = {
    "diagnosis":"pathology diagnosis cancer type",
    "stage":"stage staging oncology consultation referral note",
    "treatment":"treatment history medication reconciliation prior treatment",
    "biomarkers":"biomarker testing laboratory result report pending",
    "goal":"patient wants goal referral appointment questions",
}
QUESTIONS = {
    "diagnosis":"Do you have a diagnosis or pathology report you can share?",
    "stage":"Could your care team verify the stage documented in your records?",
    "treatment":"Can you share the treatment history or latest medication list?",
    "biomarkers":"Do you have a biomarker report, or is testing still pending?",
    "goal":"What would you most like help understanding before your next appointment?",
}
def tokenize(s):
    return re.findall(r"[a-z0-9]+", s.lower())

def retrieve(case, query, k=5, records=RECORDS):
    """Filter patient ID before scoring. Return only positive-score evidence."""
    docs = [d for d in records if d.case == case]
    if not docs: return []
    tokens = [tokenize(d.text + " " + d.source + " " + d.field) for d in docs]
    avgdl = sum(map(len,tokens))/len(tokens)
    df = Counter(t for doc in tokens for t in set(doc))
    scored=[]
    for doc, words in zip(docs,tokens):
        tf=Counter(words)
        score=0.0
        for q in set(tokenize(query)):
            if not tf[q]: continue
            idf=math.log(1+(len(docs)-df[q]+0.5)/(df[q]+0.5))
            score += idf*tf[q]*2.5/(tf[q]+1.5*(0.25+0.75*len(words)/avgdl))
        if score > 0: scored.append((doc,score))
    return sorted(scored,key=lambda x:(-x[1],x[0].id))[:max(0,k)]

def intake(case, records=RECORDS):
    """Structured, deterministic generation. Never invent an absent field."""
    if case not in {d.case for d in records}: raise ValueError("Unknown synthetic case")
    fields=[]
    for field,query in QUERIES.items():
        # Records are indexed with their field tag, so searching for the tag too means a
        # record for this field is always found, even if its text shares no query words
        # (e.g. "HER2 positive" for biomarkers). Otherwise it would be wrongly marked missing.
        hits = [(doc,score) for doc,score in retrieve(case,field+" "+query,k=len(records),records=records) if doc.field==field]
        values=list(dict.fromkeys(d.value for d,_ in hits))
        if not values:
            status="missing"; summary="No supporting record found."
        elif len(values)>1:
            status="conflict"; summary="Conflicting documentation: " + " / ".join(values)
        elif re.search(r"pending|unavailable",values[0],re.I):
            status="incomplete"; summary=values[0]
        else:
            status="documented"; summary=values[0]
        fields.append({"field":field,"status":status,"summary":summary,
                       "evidence":[{**asdict(d),"score":round(s,3)} for d,s in hits],
                       "follow_up":QUESTIONS[field] if status!="documented" else None})
    return {"case":case,"fields":fields,"summary":"; ".join(f'{f["field"]}: {f["summary"]}' for f in fields),
            "documented_count":sum(f["status"]=="documented" for f in fields),
            "disclaimer":"Fictional records only. Intake support prototype, not medical advice or a clinical decision system."}
