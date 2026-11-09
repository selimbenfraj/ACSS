"""Persistent dense retrieval when configured; honest TF-IDF fallback otherwise."""
from __future__ import annotations
import hashlib, json, uuid
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from app.config import settings

SUPPORTED={".txt", ".md"}; CHUNK_SIZE=1100; CHUNK_OVERLAP=160

def _root() -> Path:
    root=Path(settings.knowledge_dir)
    if not root.is_absolute(): root=Path(__file__).resolve().parents[2]/root
    root.mkdir(parents=True, exist_ok=True); return root

def _chunk(text: str) -> list[str]:
    cleaned="\n".join(line.rstrip() for line in text.replace("\r\n","\n").splitlines()).strip()
    chunks=[]; start=0
    while start<len(cleaned):
        end=min(len(cleaned), start+CHUNK_SIZE)
        if end<len(cleaned):
            boundary=max(cleaned.rfind("\n",start+CHUNK_SIZE//2,end),cleaned.rfind(". ",start+CHUNK_SIZE//2,end))
            if boundary>start: end=boundary+1
        piece=cleaned[start:end].strip()
        if piece: chunks.append(piece)
        if end>=len(cleaned): break
        start=max(start+1,end-CHUNK_OVERLAP)
    return chunks

def documents() -> list[dict[str,Any]]:
    found=[]
    for path in sorted(_root().rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            try: found.append({"name":path.name,"path":str(path),"content":path.read_text(encoding="utf-8")})
            except (OSError,UnicodeError): pass
    return found

def _passages() -> list[dict[str,Any]]:
    result=[]
    for doc in documents():
        for index,content in enumerate(_chunk(doc["content"]),1):
            digest=hashlib.sha256(f"{doc['name']}:{index}:{content}".encode()).hexdigest()[:40]
            result.append({"source":doc["name"],"chunk":index,"source_id":digest,"content":content})
    return result

@lru_cache(maxsize=2)
def _embedder(model_name: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name, device="cpu")

def _qdrant_collection() -> str:
    suffix=hashlib.sha1(settings.embedding_model.encode("utf-8")).hexdigest()[:8]
    return f"{settings.qdrant_collection}_{suffix}"

def _qdrant_request(method: str, path: str, payload: dict | None = None) -> dict:
    data=json.dumps(payload).encode("utf-8") if payload is not None else None
    headers={"Content-Type":"application/json"}
    if settings.qdrant_api_key: headers["api-key"]=settings.qdrant_api_key
    request=Request(settings.qdrant_url.rstrip("/")+path,data=data,headers=headers,method=method)
    with urlopen(request,timeout=8) as response:
        raw=response.read()
        return json.loads(raw.decode("utf-8")) if raw else {}

def _ensure_qdrant_collection(collection: str, dimension: int) -> bool:
    try:
        _qdrant_request("GET",f"/collections/{collection}")
        return False
    except HTTPError as exc:
        if exc.code != 404: raise
        _qdrant_request("PUT",f"/collections/{collection}",{"vectors":{"size":dimension,"distance":"Cosine"}})
        return True

def _sync_dense(passages: list[dict], db):
    from sqlalchemy import select
    from app.models.operations import KnowledgeChunk
    model_name=settings.embedding_model; model=_embedder(model_name)
    ids={p["source_id"] for p in passages}
    existing=db.scalars(select(KnowledgeChunk).where(KnowledgeChunk.embedding_model==model_name)).all()
    by_id={row.source_id:row for row in existing}
    stale=[row for row in existing if row.source_id not in ids]
    for row in stale: db.delete(row)
    missing=[p for p in passages if p["source_id"] not in by_id]
    if missing:
        vectors=model.encode([p["content"] for p in missing],normalize_embeddings=True,show_progress_bar=False)
        for passage,vector in zip(missing,vectors):
            db.add(KnowledgeChunk(source_id=passage["source_id"],source=passage["source"],chunk=passage["chunk"],content=passage["content"],embedding_json=json.dumps(vector.tolist()),embedding_model=model_name))
        db.flush()
    current=db.scalars(select(KnowledgeChunk).where(KnowledgeChunk.embedding_model==model_name)).all()
    if not current:
        collection=_qdrant_collection()
        if stale:
            try:
                stale_ids=[str(uuid.uuid5(uuid.NAMESPACE_URL,row.source_id)) for row in stale]
                _qdrant_request("POST",f"/collections/{collection}/points/delete?wait=true",{"points":stale_ids})
            except HTTPError as exc:
                if exc.code != 404: raise
        db.commit(); return model, [], collection
    collection=_qdrant_collection(); dimension=len(json.loads(current[0].embedding_json))
    created=_ensure_qdrant_collection(collection,dimension)
    needs_sync=bool(missing or stale or created)
    if not needs_sync:
        info=_qdrant_request("GET",f"/collections/{collection}").get("result",{})
        needs_sync=info.get("points_count") != len(current)
    if stale:
        stale_ids=[str(uuid.uuid5(uuid.NAMESPACE_URL,row.source_id)) for row in stale]
        _qdrant_request("POST",f"/collections/{collection}/points/delete?wait=true",{"points":stale_ids})
    # Re-upsert only when the corpus changed or Qdrant lost its persisted points.
    if needs_sync:
        for offset in range(0,len(current),256):
            batch=current[offset:offset+256]
            points=[{"id":str(uuid.uuid5(uuid.NAMESPACE_URL,row.source_id)),"vector":json.loads(row.embedding_json),"payload":{"source":row.source,"chunk":row.chunk,"source_id":row.source_id,"content":row.content}} for row in batch]
            _qdrant_request("PUT",f"/collections/{collection}/points?wait=true",{"points":points})
    db.commit()
    return model,current,collection

def _dense_retrieve(query: str, passages: list[dict], db, limit: int, min_score: float):
    model,rows,collection=_sync_dense(passages,db)
    if not rows:return []
    query_vector=model.encode([query],normalize_embeddings=True,show_progress_bar=False)[0]
    response=_qdrant_request("POST",f"/collections/{collection}/points/search",{"vector":query_vector.tolist(),"limit":max(1,min(limit,10)),"with_payload":True,"score_threshold":min_score})
    hits=response.get("result",[])
    return [{**hit.get("payload",{}),"score":round(float(hit.get("score",0)),4),"citation":f"[{index}]","retrieval_mode":"dense_sentence_transformer_qdrant"} for index,hit in enumerate(hits,1) if hit.get("payload")]

def retrieve(query: str, limit: int=4, min_score: float=0.035, db=None) -> list[dict[str,Any]]:
    query=(query or "").strip()
    if not query:return []
    passages=_passages()
    if not passages:return []
    if db is not None and settings.embedding_enabled:
        try:
            dense=_dense_retrieve(query,passages,db,limit,min_score)
            if dense:return dense
        except Exception:
            db.rollback()
    vectorizer=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,strip_accents="unicode",max_features=50000)
    try: matrix=vectorizer.fit_transform([p["content"] for p in passages]); query_vector=vectorizer.transform([query])
    except ValueError:return []
    scores=cosine_similarity(query_vector,matrix).ravel(); ranked=sorted(enumerate(scores),key=lambda x:x[1],reverse=True)
    results=[]
    for index,score in ranked:
        if score<min_score or len(results)>=max(1,min(limit,10)):continue
        results.append({**passages[index],"score":round(float(score),4),"citation":f"[{len(results)+1}]","retrieval_mode":"sparse_tfidf_vector_search"})
    return results

def index_documents(db) -> dict[str, Any]:
    """Embed and persist current chunks in Qdrant, with SQL metadata/cache."""
    passages=_passages()
    if not passages:
        return {"indexed":False,"mode":"sparse_tfidf_vector_search","chunks":0,"reason":"No knowledge documents are available to index"}
    if not settings.embedding_enabled:
        return {"indexed":False,"mode":"sparse_tfidf_vector_search","chunks":len(passages),"reason":"Dense embeddings are disabled"}
    try:
        _,rows,collection=_sync_dense(passages,db)
        return {"indexed":True,"mode":"dense_sentence_transformer_qdrant","chunks":len(passages),"indexed_vectors":len(rows),"collection":collection,"embedding_model":settings.embedding_model,"vector_database":"Qdrant"}
    except Exception as exc:
        db.rollback()
        return {"indexed":False,"mode":"sparse_tfidf_vector_search","chunks":len(passages),"reason":f"Dense embedding/vector database unavailable: {type(exc).__name__}"}


def knowledge_summary(db=None) -> dict[str,Any]:
    docs=documents(); dense_available=False; dense_chunks=0
    if settings.embedding_enabled and db is not None:
        try:
            import sentence_transformers  # noqa: F401
            from sqlalchemy import select, func
            from app.models.operations import KnowledgeChunk
            dense_chunks=db.scalar(select(func.count(KnowledgeChunk.id)).where(KnowledgeChunk.embedding_model==settings.embedding_model)) or 0
            if dense_chunks:
                try:
                    _qdrant_request("GET",f"/collections/{_qdrant_collection()}")
                    dense_available=True
                except Exception:
                    dense_available=False
        except ImportError: pass
    return {"document_count":len(docs),"chunk_count":sum(len(_chunk(d["content"])) for d in docs),"dense_indexed_chunks":dense_chunks,"character_count":sum(len(d["content"]) for d in docs),"retrieval_mode":"dense_sentence_transformer_qdrant" if dense_available else "sparse_tfidf_vector_search","embedding_model":settings.embedding_model if dense_available else None,"vector_database":"Qdrant" if dense_available else None,"generation_mode":"extractive_grounded_fallback_or_configured_llm"}
