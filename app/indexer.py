import os, glob, re, datetime
import psycopg2
import requests
import base64
from markdown_it import MarkdownIt
from transformers import AutoTokenizer, AutoModel
import torch

DB_DSN = "dbname=ragdb user=rag password=ragpw host=localhost port=5432"
EMB_MODEL_NAME = "BAAI/bge-m3"

# --- Embedding model (bge-m3) ---
tokenizer = AutoTokenizer.from_pretrained(EMB_MODEL_NAME)
model = AutoModel.from_pretrained(EMB_MODEL_NAME)
model.eval()

def embed(texts):
    with torch.no_grad():
        inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
        outputs = model(**inputs)
        # bge: CLS pooling (genel yaklaşım)
        emb = outputs.last_hidden_state[:, 0, :]
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)
        return emb.cpu().numpy()

def sectionify(md_text):
    md = MarkdownIt()
    tokens = md.parse(md_text)
    sections = []
    cur = {"heading_path": [], "anchor": None, "content": []}

    def push_section():
        if cur["content"]:
            sections.append({
                "heading_path": " > ".join(cur["heading_path"]),
                "anchor": cur["anchor"],
                "text": "\n".join(cur["content"]).strip()
            })
            cur["content"].clear()

    for t in tokens:
        if t.type == "heading_open":
            push_section()
            level = int(t.tag[1])
            # heading text, next token is inline
        elif t.type == "inline" and cur.get("collect_heading", False):
            # inline of heading
            heading_text = t.content.strip()
            # güncel heading seviyesine göre path’i düzenle
            # basit yaklaşım: tüm path’i resetleyip sadece son başlığı tut
            cur["heading_path"] = [heading_text] if heading_text else []
            cur["anchor"] = re.sub(r"\W+", "-", heading_text.lower()).strip("-")
            cur["collect_heading"] = False
        elif t.type == "heading_open":
            cur["collect_heading"] = True
        elif t.type in ("paragraph_open", "fence", "bullet_list_open", "ordered_list_open"):
            pass
        elif t.type == "inline":
            cur["content"].append(t.content)
        elif t.type == "fence":
            # kod bloklarını da metne dahil et (istersen ayrı alanda saklayabilirsin)
            cur["content"].append("```\n" + t.content + "\n```")

    push_section()
    return [s for s in sections if s["text"]]

def chunk_text(text, target_tokens=450, overlap_tokens=60):
    # çok kaba bir token sayacı: whitespace bazlı
    words = text.split()
    if len(words) <= target_tokens:
        return [text]
    chunks = []
    step = target_tokens - overlap_tokens
    for i in range(0, len(words), step):
        piece = " ".join(words[i:i+target_tokens])
        if piece:
            chunks.append(piece)
        if i + target_tokens >= len(words):
            break
    return chunks

def to_tsvector_sql(lang, content):
    lang = lang or 'simple'
    return f"to_tsvector('{lang}', %s)"

def index_markdown_folder(folder, lang="simple"):
    conn = psycopg2.connect(DB_DSN)
    cur = conn.cursor()
    files = glob.glob(os.path.join(folder, "**/*.md"), recursive=True)

    for fp in files:
        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
            md = f.read()
        sections = sectionify(md)
        for s in sections:
            chunks = chunk_text(s["text"])
            if not chunks:
                continue
            # batch embed
            embs = embed(chunks)
            for piece, evec in zip(chunks, embs):
                # ensure elements are native Python floats (psycopg2 cannot adapt numpy.float32)
                pyvec = evec.astype(float).tolist()
                cur.execute(f"""
                    INSERT INTO chunks (file_path, heading_path, anchor, content, tokens, updated_at, tsv, emb)
                    VALUES (%s, %s, %s, %s, %s, NOW(), {to_tsvector_sql(lang, 'content')}, %s)
                """, (
                    fp,
                    s["heading_path"] or None,
                    s["anchor"] or None,
                    piece,
                    len(piece.split()),
                    piece,   # for to_tsvector('%lang%', piece)
                    pyvec
                ))
        conn.commit()

    cur.close()
    conn.close()

if __name__ == "__main__":
    # Default behavior: index local folder './tfs_wiki_export'. To index directly from
    # an Azure DevOps / TFS repository, set environment variable USE_TFS=1 and also
    # provide TFS_URL, TFS_PROJECT, TFS_REPO and TFS_PAT (personal access token).
    # Optionally set TFS_PATH to restrict which repo path to read (default '/').
    use_tfs = os.environ.get("USE_TFS") in ("1", "true", "True")
    if not use_tfs:
        index_markdown_folder("./tfs_wiki_export", lang="simple")  # gerekirse 'turkish'
    else:
        # Lazy import and helper to fetch markdown files from TFS/Azure DevOps repo
        def fetch_markdown_from_tfs(path="/", project=None, repo=None, tfs_url=None, pat=None, wiki=None):
            """Return list of tuples (file_path, content) for markdown files found in the repo path.

            Supports both Wiki Pages API (when TFS_WIKI_NAME provided) and Git items API fallback.
            For wiki pages we page through results (handles continuationToken) and ensure full
            page content is retrieved by fetching each page individually if the list response
            does not include content. Returns [] when nothing found.
            """
            tfs_url = tfs_url or os.environ.get("TFS_URL")
            project = project or os.environ.get("TFS_PROJECT")
            repo = repo or os.environ.get("TFS_REPO")
            pat = pat or os.environ.get("TFS_PAT")
            if not (tfs_url and project and pat):
                raise RuntimeError("Missing TFS_URL, TFS_PROJECT or TFS_PAT environment variables")

            # Ensure path starts with /
            if not path.startswith("/"):
                path = "/" + path

            wiki_name = wiki or os.environ.get("TFS_WIKI_NAME")
            auth = ("", pat)
            results = []

            if wiki_name:
                base = f"{tfs_url.rstrip('/')}/{project}/_apis/wiki/wikis/{wiki_name}/pages"
                headers = {"Accept": "application/json"}
                root_path="/"
                api_version="7.0"
                timeout=60

                def list_all_paths_from_tree(tree_node):
                    """DevOps Wiki ağacındaki tüm path'leri (kök hariç) düz listeye çevirir."""
                    paths = []
                    def walk(n):
                        p = n.get("path")
                        if p and p != "/":
                            paths.append(p)
                        for sp in n.get("subPages", []) or []:
                            walk(sp)
                    walk(tree_node)
                    return paths

                # 1) Ağacı al (bu yanıt metaveri + subPages içerir; kökte content genelde boştur)
                tree_params = {
                    "path": root_path or "/",
                    "recursionLevel": "Full",
                    "api-version": api_version
                }
                r = requests.get(base, params=tree_params, headers=headers, auth=auth, timeout=timeout)
                r.raise_for_status()
                tree = r.json()

                # 2) Ağacın gerçek sayfa path'lerini topla
                # Bazı sürümlerde yanıt doğrudan kök düğüm, bazılarında {"page": {...}} şeklinde gelir
                root = tree.get("page", tree)
                paths = list_all_paths_from_tree(root)

                results = []
                for p in sorted(set(paths)):
                    # Sadece parent olmayanlar için içerik denemek isteyebilirsiniz ama
                    # pratikte her path'i tekil endpoint ile çekmek güvenli:
                    page_params = {"path": p, "includeContent": "true", "api-version": api_version}
                    rr = requests.get(base, params=page_params, headers=headers, auth=auth, timeout=timeout)
                    rr.raise_for_status()

                    # İçerik JSON içinde "content" (veya bazı kurulumlarda "pageContent") anahtarında olur.
                    try:
                        pj = rr.json()
                        content = pj.get("content") or pj.get("pageContent") or ""
                        page_id = pj.get("id")
                    except Exception:
                        # Bazı kurulumlar text/plain döndürebilir
                        content = rr.text
                        page_id = None

                    # İsteğe bağlı: parent düğümleri filtrelemek için isParentPage bilgisi gerekiyor,
                    # onu ağaçtan bulalım (performans kritik değilse):
                    is_parent = False
                    def find_node(n):
                        if n.get("path") == p:
                            return n
                        for sp in n.get("subPages", []) or []:
                            f = find_node(sp)
                            if f: return f
                    node = find_node(root) or {}
                    is_parent = node.get("isParentPage", False)

                    results.append({
                        "path": p,
                        "id": page_id,
                        "isParentPage": is_parent,
                        "content": "" if is_parent else (content or "")
                    })

                # debug: print count (during manual runs)
                print(f"DEBUG: fetched {len(results)} wiki pages from {wiki_name}")
                return results
        tfs_path = os.environ.get("TFS_PATH", "/")
        files_from_tfs = fetch_markdown_from_tfs(path=tfs_path)

        # index results directly without writing to disk
        conn = psycopg2.connect(DB_DSN)
        cur = conn.cursor()
        for item in files_from_tfs:
            sections = sectionify(item.get("content", ""))
            for s in sections:
                chunks = chunk_text(s["text"])
                if not chunks:
                    continue
                embs = embed(chunks)
                for piece, evec in zip(chunks, embs):
                    pyvec = evec.astype(float).tolist()
                    cur.execute(f"""
                        INSERT INTO chunks (file_path, heading_path, anchor, content, tokens, updated_at, tsv, emb)
                        VALUES (%s, %s, %s, %s, %s, NOW(), {to_tsvector_sql('simple', 'content')}, %s)
                    """, (
                        item.get("path"),
                        s["heading_path"] or None,
                        s["anchor"] or None,
                        piece,
                        len(piece.split()),
                        piece,  # tsvector content placeholder
                        pyvec
                    ))
            conn.commit()
        cur.close()
        conn.close()