from fastapi import FastAPI
from fastapi import Request
import traceback
from pydantic import BaseModel
import psycopg2, psycopg2.extras
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch, requests, math

DB_DSN = "dbname=ragdb user=rag password=ragpw host=localhost port=5432"
EMB_MODEL_NAME = "BAAI/bge-m3"
RERANK_MODEL = "BAAI/bge-reranker-base"
OLLAMA_URL = "http://localhost:11434/api/generate"
LLM_MODEL = "qwen2.5-coder:7b"  # Ollama modeli

# --- Embedding (query) ---
from transformers import AutoTokenizer, AutoModel
emb_tok = AutoTokenizer.from_pretrained(EMB_MODEL_NAME)
emb_mod = AutoModel.from_pretrained(EMB_MODEL_NAME)
emb_mod.eval()

def embed_query(q: str):
    with torch.no_grad():
        inp = emb_tok([q], padding=True, truncation=True, return_tensors="pt")
        out = emb_mod(**inp)
        v = out.last_hidden_state[:,0,:]
        v = torch.nn.functional.normalize(v, p=2, dim=1)
        return v.cpu().numpy()[0].tolist()

# --- Re-ranker ---
rr_tok = AutoTokenizer.from_pretrained(RERANK_MODEL)
rr_mod = AutoModelForSequenceClassification.from_pretrained(RERANK_MODEL)
rr_mod.eval()

def rerank(query: str, candidates: list[str], top_k=8):
    if not candidates:
        return []

    # For large candidate lists (hundreds of pages/chunks) do inference in batches
    # to avoid large memory spikes from a single big tokenization / model forward.
    pairs = [(query, c) for c in candidates]
    scores = []
    batch_size = 64  # sensible default; tune based on GPU/CPU memory
    with torch.no_grad():
        for i in range(0, len(pairs), batch_size):
            batch_pairs = pairs[i:i+batch_size]
            batch = rr_tok.batch_encode_plus(batch_pairs, padding=True, truncation=True, return_tensors="pt")
            out = rr_mod(**batch).logits.squeeze(-1).cpu()
            # out may be a tensor scalar when batch_size==1
            if out.ndim == 0:
                scores.append(float(out.item()))
            else:
                scores.extend([float(x) for x in out.tolist()])

    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return [c for c,_ in ranked[:top_k]]

# --- DB helpers ---
def fetch_lexical(query: str, k=100, lang='simple'):
    conn = psycopg2.connect(DB_DSN)
    cur = conn.cursor(cursor_factory=psycopg2.extras.DictCursor)
    cur.execute(f"""
        SELECT id, content, heading_path, file_path, anchor,
               ts_rank(tsv, plainto_tsquery('{lang}', %s)) AS score
        FROM chunks
        WHERE tsv @@ plainto_tsquery('{lang}', %s)
        ORDER BY score DESC
        LIMIT %s
    """, (query, query, k))
    rows = cur.fetchall()
    cur.close(); conn.close()
    return rows

def fetch_vector(qvec, k=100):
    conn = psycopg2.connect(DB_DSN)
    cur = conn.cursor(cursor_factory=psycopg2.extras.DictCursor)
    # pgvector expects a 'vector' value, psycopg2 will send Python lists as SQL arrays
    # which don't automatically match the vector type. Construct a vector literal
    # like ARRAY[... ]::vector and use it directly in the query.
    if hasattr(qvec, 'tolist'):
        seq = qvec.tolist()
    else:
        seq = list(qvec)
    # make sure numbers are cast to float textual representation
    vec_vals = ",".join(str(float(x)) for x in seq)
    # build a textual vector literal like '[0.1,0.2,...]' and cast to vector in SQL
    vec_text = f"[{vec_vals}]"

    # Use parameterized query and cast the parameter to vector to ensure PostgreSQL
    # sees a 'vector' type rather than a numeric[] (which causes operator type errors).
    cur.execute("""
        SELECT id, content, heading_path, file_path, anchor,
               1 - (emb <=> %s::vector) AS score
        FROM chunks
        ORDER BY emb <=> %s::vector
        LIMIT %s
    """, (vec_text, vec_text, k))
    rows = cur.fetchall()
    cur.close(); conn.close()
    return rows

# --- MMR (çeşitlilik) ---
def mmr(cands, query_vec, lambda_mult=0.7, top_k=20):
    # cands: list of dict with 'emb' yok -> basit skorlarla yapacağız; burada vector skorlarımız var ama içerik vektörü yok.
    # Basit proxy: farklı file_path/heading_path karışımı olacak şekilde skor + çeşitlilik = heurstik
    # Pratikte: içerik embedding'lerini de döndürüp gerçek MMR yapabilirsin.
    # Şimdilik farklı dosya/başlık çeşitliliği sağlayan basit bir filtre uygulayalım.
    picked, seen_keys = [], set()
    for r in sorted(cands, key=lambda x: x['score'], reverse=True):
        key = (r['file_path'], r['heading_path'])
        if key not in seen_keys or len(picked) < 5:
            picked.append(r)
            seen_keys.add(key)
        if len(picked) >= top_k: break
    return picked

# --- LLM çağrısı (Ollama) ---
def ollama_generate(prompt: str):
    r = requests.post(OLLAMA_URL, json={
        "model": LLM_MODEL,
        "prompt": prompt,
        "stream": False
    }, timeout=120)
    try:
        r.raise_for_status()
    except requests.exceptions.HTTPError as e:
        # include response body for debugging and provide actionable hint for 404
        body = None
        try:
            body = r.json()
        except Exception:
            body = r.text
        if r.status_code == 404:
            raise RuntimeError(f"Ollama endpoint not found (404). Check OLLAMA_URL and Ollama server. Response: {body}")
        raise RuntimeError(f"Ollama API error {r.status_code}: {body}")

    # expect JSON with 'response' key (Ollama)
    try:
        return r.json().get("response", "")
    except Exception:
        return r.text

# --- FastAPI ---
app = FastAPI()

class QueryIn(BaseModel):
    query: str
    mode: str | None = "answer"   # "searchOnly" | "answer"
    k: int | None = 8
    lang: str | None = "simple"

@app.post("/query")
def query_api(inp: QueryIn):
    qvec = embed_query(inp.query)
    lx = fetch_lexical(inp.query, k=100, lang=inp.lang or "simple")
    vx = fetch_vector(qvec, k=100)

    # Union & normalize skorlar
    def norm(rows):
        if not rows: return []
        smax = max(r['score'] for r in rows) or 1.0
        return [{**dict(r), "score": (r["score"]/smax)} for r in rows]

    pool = { r['id']: dict(r) for r in (norm(lx)+norm(vx)) }  # id ile birleştir
    merged = list(pool.values())

    # Basit çeşitlilik (MMR yerine heüristik) + topN
    diverse = mmr(merged, qvec, top_k=max(20, inp.k or 8))

    # Re-rank (query, content)
    contents = [d.get('content') for d in diverse]
    # debug: ensure contents are strings
    try:
        print(f"DEBUG: rerank candidate count={len(contents)}")
        for i, c in enumerate(contents[:5]):
            print(f"DEBUG: candidate[{i}] type={type(c)} repr={repr(c)[:200]}")
    except Exception as _:
        pass
    reranked_contents = rerank(inp.query, contents, top_k=inp.k or 8)

    # Nihai seti meta ile eşleştir
    final = []
    for c in reranked_contents:
        meta = next(m for m in diverse if m['content'] == c)
        final.append(meta)

    if inp.mode == "searchOnly":
        return {"query": inp.query, "chunks": final}

    # Prompt inşası (citation’lı)
    ctx = []
    for i, m in enumerate(final, 1):
        src = f"{m['file_path']}#{m['anchor']}" if m.get('anchor') else m['file_path']
        head = m['heading_path'] or ""
        ctx.append(f"[{i}] {head}\n{m['content']}\n(Kaynak: {src})")
    context_block = "\n\n---\n\n".join(ctx)

    prompt = f"""
        Aşağıdaki kurumsal doküman alıntılarına dayanarak soruya cevap ver.
        - Sadece verilen alıntılara dayan.
        - Emin değilsen "Kaynakta yok" de.
        - Cümlelerin sonuna mümkünse [Kaynak i] notasyonu ekle.

        Soru: {inp.query}

        Kontekst:
        {context_block}

        Cevap:
        """
    answer = ollama_generate(prompt)
    return {"answer": answer, "sources": [
        {"i": i+1, "file_path": m["file_path"], "heading_path": m["heading_path"], "anchor": m["anchor"]}
        for i, m in enumerate(final)
    ]}


@app.post("/rpc")
async def rpc_endpoint(req: Request):
    """Simple JSON-RPC endpoint. Supports method 'wiki.search' with params {"query": "..."}.

    This maps to the existing search pipeline and returns the 'searchOnly' result.
    """
    try:
        body = await req.json()
    except Exception as e:
        return {"jsonrpc": "2.0", "error": {"code": -32700, "message": "Parse error"}, "id": None}

    jsonrpc = body.get("jsonrpc")
    method = body.get("method")
    params = body.get("params") or {}
    rid = body.get("id")

    if method == "wiki.search":
        q = params.get("query") if isinstance(params, dict) else None
        if not q:
            return {"jsonrpc": "2.0", "error": {"code": -32602, "message": "Invalid params"}, "id": rid}
        # Build QueryIn and call searchOnly
        inp = QueryIn(query=q, mode="search", k=params.get("k", 8), lang=params.get("lang", "simple"))
        try:
            res = query_api(inp)
            return {"jsonrpc": "2.0", "result": res, "id": rid}
        except Exception as e:
            tb = traceback.format_exc()
            return {"jsonrpc": "2.0", "error": {"code": -32000, "message": f"{str(e)}\n{tb}"}, "id": rid}

    return {"jsonrpc": "2.0", "error": {"code": -32601, "message": "Method not found"}, "id": rid}
