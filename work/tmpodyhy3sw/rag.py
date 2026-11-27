from pathlib import Path
DOCUMENTS_DIR=Path(__file__).parent / "documents"
DOCUMENTS_DIR.mkdir()
def answer(*a): return ("answer", [])
def delete_document(name): return {"filename":name,"removed_chunks":15}
def document_inventory(): return [{"name":"sample.pdf","size_bytes":277913,"chunks":15,"status":"Indexed","message":"Added to the knowledge base."}]
def document_metrics(): return {"total_documents":1,"total_chunks":15,"indexed_documents":1,"pending_or_failed":0}
def enqueue_unindexed_documents(paths): return 0
def generate_quiz(*a): return []
def indexing_in_progress(): return False
def indexing_snapshot(): return []
