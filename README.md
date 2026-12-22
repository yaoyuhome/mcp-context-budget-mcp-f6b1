# [MCP/CLI] AI 上下文预算与 Token 热点审计器 (`mcp-context-budget-mcp-f6b1`)

Zero-external-dependency Python 3.11+ CLI and JSON-RPC 2.0 stdio **Model Context Protocol (MCP)** server that audits repository token budgets, flags context-window hotspots, and generates prioritized file slices for AI coding workflows.

## Key Features

- **Zero External Dependencies**: Runs on pure Python 3.11+ standard library—no `pip` bloat, no native build tools, instant startup.
- **Repository Token Budget Audit (`audit_context_budget`)**: Estimates token consumption across source, config, docs, tests, data, lockfiles, and generated assets; respects `.gitignore` and skips binary files.
- **Context-Window Hotspot Detection**: Automatically flags oversized files, minified/long-line files (`>= 500` chars), lockfile/generated artifacts, and data bloat with actionable token-saving recommendations.
- **Prioritized File Slicer (`generate_context_slice`)**: Packs the highest-signal files into any target token budget (`balanced`, `code_first`, `focus_first`, or `smallest_first`) with keyword/symbol focus boosting.
- **Single-File Token Inspector (`inspect_file_tokens`)**: Breaks down a file into line chunks and highlights long-line density hotspots.

## Installation

Run directly with Python 3.11+ (no installation required):

```bash
python3 server.py --help
```

Or install as a local CLI package:

```bash
pip install .
mcp-context-budget --help
```

## MCP Configuration (`mcp_config.json`)

Add the server to your MCP client configuration (Claude Desktop, Cursor, Antigravity, etc.):

```json
{
  "mcpServers": {
    "context-budget-auditor": {
      "command": "python3",
      "args": ["/absolute/path/to/server.py", "mcp"]
    }
  }
}
```

If installed via `pip install .`, you can also use the console script directly:

```json
{
  "mcpServers": {
    "context-budget-auditor": {
      "command": "mcp-context-budget",
      "args": ["mcp"]
    }
  }
}
```

### Exposed MCP Tools

| Tool | Purpose |
| --- | --- |
| `audit_context_budget` | Audit repository token usage, directory/category shares, and context hotspots. |
| `generate_context_slice` | Generate a prioritized list (or content bundle) of files within a token budget. |
| `inspect_file_tokens` | Inspect per-chunk token counts and long-line hotspots for a single file. |

## CLI Examples

```bash
# Audit current repository against a 128k context window
python3 server.py audit . --budget 128000 --top 15

# Output machine-readable JSON audit report
python3 server.py audit . --budget 64000 --json

# Generate a focused 32k token slice for authentication-related coding
python3 server.py slice . --budget 32000 --focus auth --focus jwt --strategy focus_first

# Inspect a single large file in 50-line chunks
python3 server.py inspect server.py --chunk-lines 50

# Start the JSON-RPC 2.0 MCP server over stdio
python3 server.py mcp
```

## Testing

```bash
python3 -m unittest discover -q
```

## Support & Open Source

If this tool saves you tokens and time, consider supporting open-source sustainability:
https://opencollective.com/opensource
