RAG demo workspace
RAG demo workspace

Quick start

1. Start services (Postgres, Ollama, app):

   docker compose up -d --build

2. Pull a model into Ollama (example):

   # run this on the host where Docker Compose is running
   docker compose exec ollama ollama pull qwen2.5:7b-instruct

3. Verify Ollama has the model and is serving:

   docker compose exec ollama ollama list
   curl -s http://localhost:11434/api/tags

4. Index your wiki (one-off):

   docker compose run --rm indexer

5. Query the app (JSON-RPC example):

   curl -s -X POST http://localhost:5080/rpc -H "Content-Type: application/json" -d '{"jsonrpc":"2.0","method":"wiki.search","params":{"query":"rate limit","k":5},"id":1}'

Notes

- If Ollama's healthcheck fails due to missing `curl` in the image, that is harmless for development; the service often runs fine but the built-in healthcmd uses curl which may not exist. Use `docker compose logs -f ollama` and `docker compose exec ollama ollama list` to inspect.
- Adjust `LLM_MODEL` in `docker-compose.yml` to match the exact model name you pulled into Ollama.

## VS Code: MCP server başlatma ve Copilot Chat ile sorgu

Aşağıdaki adımlar VS Code içinde MCP sunucusunu çalıştırıp Copilot Chat panelinden `tfsmcp.answer` aracını çağırmak içindir.

1) MCP sunucusunu VS Code'da başlatma

- VS Code içinde Ctrl+Shift+P tuşlarına basın (Komut Paleti açılır).
- Komut paletine "MCP: Start server" yazıp varsa çalıştırın.
- Eğer bu komut mevcut değilse, bir terminal açın ve `mcp` klasöründe manuel olarak başlatın:

```powershell
cd mcp
npm start
```

2) Copilot Chat panelinden `tfsmcp.answer` komutunu çalıştırma

- Copilot Chat panelini açın (VS Code'un Copilot Chat uzantısını kullanıyorsanız yan panelde olur).
- Aşağıdaki satırı Copilot Chat sorgu alanına yapıştırıp gönderin:

```json
tfsmcp.answer {"query": "Bilal kaç yaşında ve kimdir"}
```

- MCP sunucusu ve arka uç (RAG API) doğru çalışıyorsa Copilot Chat size RAG tarafından üretilmiş yanıt ve kaynakları döndürecektir.

Not: RAG uygulaması ve Ollama/LLM servisleri çalışır durumda olmalıdır (Quick start bölümündeki adımları takip edin).
