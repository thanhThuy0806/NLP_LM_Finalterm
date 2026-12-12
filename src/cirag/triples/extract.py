"""NER rồi trích triple bằng LLM, ghi cache kèm provenance (B)."""

def extract_triples(backend, doc):
    """Trả về list[{"triple":[s,r,o], "doc_id":..., "sent_id":...}]. Prompt: prompts/ner.txt, prompts/triple.txt"""
    raise NotImplementedError

