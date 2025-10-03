// server.mjs  —  Modern MCP (registerTool)
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import fetch from "node-fetch";

const RAG_API = process.env.RAG_API || "http://localhost:5080";
const DEFAULT_K = Number(process.env.K || 8);
const DEFAULT_LANG = process.env.LANG || "simple";
const API_KEY = process.env.API_KEY || null;

async function callQuery({ query, mode, k, lang }) {
  const body = { query, mode, k: k ?? DEFAULT_K, lang: lang ?? DEFAULT_LANG };
  const headers = { "Content-Type": "application/json; charset=utf-8" };
  if (API_KEY) headers["Authorization"] = `Bearer ${API_KEY}`;
  const r = await fetch(`${RAG_API}/query`, { method: "POST", headers, body: JSON.stringify(body) });
  if (!r.ok) throw new Error(`RAG API error ${r.status}: ${await r.text()}`);
  return r.json();
}

const server = new McpServer({ name: "tfs-wiki-rag-mcp", version: "0.1.0" });

// --- wiki.search ---
server.registerTool(
  "tfsmcp.search",
  {
    title: "TFS Wiki Search",
    description: "TFS/Azure DevOps Wiki üzerinde ilgili parçaları (chunks) getirir.",
    inputSchema: {
      type: "object",
      properties: {
        query: { type: "string", description: "Soru/arama ifadesi" },
        k: { type: "number", description: "Kaç sonuç? (varsayılan 8)" },
        lang: { type: "string", enum: ["simple", "turkish"], description: "tsvector dili" }
      },
      required: ["query"]
    }
  },
  async ({ query, k, lang }) => {
    const res = await callQuery({ query, mode: "searchOnly", k, lang });
    return { chunks: res.chunks ?? [], query };
  }
);

// --- wiki.answer ---
server.registerTool(
  "tfsmcp.answer",
  {
    title: "TFS Wiki Answer",
    description: "Soruya RAG ile yanıt üretir ve kaynakları döndürür.",
    inputSchema: {
      type: "object",
      properties: {
        query: { type: "string", description: "Kullanıcı sorusu" },
        k: { type: "number", description: "Top-k context (varsayılan 8)" },
        lang: { type: "string", enum: ["simple", "turkish"] }
      },
      required: ["query"]
    }
  },
  async ({ query, k, lang }) => await callQuery({ query, mode: "answer", k, lang })
);

await server.connect(new StdioServerTransport());
console.error("MCP server up via stdio");
