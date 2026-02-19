# Task-Bot Technical Briefing

Telegram-based AI agent that manages a Trello workspace via natural language conversation.

## Stack

| Layer              | Technology                                                                   |
| ------------------ | ---------------------------------------------------------------------------- |
| Language           | Python 3.13+ (async)                                                         |
| Package Manager    | `uv` (`pyproject.toml`)                                                      |
| Chat Interface     | Telegram — `python-telegram-bot` v22+                                        |
| LLM Provider       | OpenRouter (`openai` SDK pointed at `https://openrouter.ai/api/v1`)          |
| Active Model       | `google/gemma-3-27b-it:free` (switchable; `gpt-oss-120b:free` commented out) |
| Trello Integration | Trello REST API via `requests`                                               |
| Config             | `.env` loaded by `python-dotenv`                                             |

## Environment Variables (`.env`)

| Key                  | Purpose                       |
| -------------------- | ----------------------------- |
| `TELEGRAM_TOKEN`     | Bot token from @BotFather     |
| `TRELLO_API_KEY`     | From Trello Power-Up Admin    |
| `TRELLO_TOKEN`       | User-scoped Trello auth token |
| `OPENROUTER_API_KEY` | LLM access via OpenRouter     |

## File Map

```
main.py            – Telegram bot entry point; polling loop + message handler
agent_logic.py     – LLM orchestration; system prompt, tool schemas, tool dispatch
trello_utils.py    – Trello REST API wrapper functions
pyproject.toml     – Project metadata & dependencies (uv)
.env               – Secret keys (not committed)
```

## Architecture — Reasoning-Action Loop

```
User (Telegram)
  │
  ▼
main.py  ──▶  handle_message()
  │               │
  │   append msg to user_memory (last 6 msgs)
  │               │
  ▼               ▼
agent_logic.py  ──▶  process_user_message(history)
  │                       │
  │   prepend SYSTEM_PROMPT, send to OpenRouter with `tools`
  │                       │
  │         ┌─────────────┴─────────────┐
  │     tool_call?                   no tool_call
  │         │                            │
  │   dispatch to                  return text reply
  │   trello_utils.*                     │
  │         │                            │
  │   return "✅ Status: …"              │
  │         └─────────────┬──────────────┘
  ▼                       ▼
main.py  ◀──  response_text sent back to Telegram
```

## Conversation Memory

- **Storage:** In-memory Python dict `user_memory` keyed by `chat_id`.
- **Window:** Only the last **6 messages** per chat are sent to the LLM.
- **Volatility:** Memory is lost on process restart — no persistence layer yet.
- **Format:** `[{"role": "user"|"assistant", "content": "…"}, …]`

## LLM System Prompt (summary)

The agent is told to:
1. Ask clarifying questions when a request is vague before acting.
2. Only invoke a tool when it has enough specifics.
3. Use `get_boards` when the user asks to list boards.
4. Keep responses concise.

## Registered Tools (Function Calling)

### `create_card`
Creates a Trello card.
- **Required args:** `board_name`, `title`
- **Optional args:** `list_name` (defaults to `"To Do"` at dispatch), `desc`
- Resolves board/list names via fuzzy search (`find_board_id`, `find_list_id`).

### `get_boards`
Lists all boards the authenticated user can access.
- No arguments.
- Returns formatted strings: `"Board Name (ID: …)"`.

### `move_card`
Moves a card to a different list (optionally a different board).
- **Required args:** `card_short_id`, `list_name`
- Resolves the card via its short ID from the Trello URL.

## Trello Utilities (`trello_utils.py`)

All functions funnel through `_request(method, endpoint, params)` which auto-injects `key`/`token`.

| Function                                | HTTP                                | Purpose                                                |
| --------------------------------------- | ----------------------------------- | ------------------------------------------------------ |
| `get_boards()`                          | GET `/members/me/boards`            | List all boards (name, id, url)                        |
| `get_lists(board_id)`                   | GET `/boards/{id}/lists`            | List all lists on a board                              |
| `find_board_id(query)`                  | GET `/members/me/boards`            | Case-insensitive substring match → `(id, name)`        |
| `find_list_id(board_id, query)`         | uses `get_lists`                    | Substring match on list name; falls back to first list |
| `create_card(board, list, title, desc)` | POST `/cards`                       | Resolves names → IDs, creates card                     |
| `move_card(short_id, list, board?)`     | PUT `/cards/{id}`                   | Move card to target list/board                         |
| `add_comment(short_id, text)`           | POST `/cards/{id}/actions/comments` | Add comment to card                                    |

> **Note:** `add_comment` exists in `trello_utils.py` but is **not yet registered** as an LLM tool in `agent_logic.py`.

## Known Bugs & Issues

1. **`messages` undefined in `process_user_message`:**
   In `agent_logic.py`, the function builds `messages` nowhere — the variable `messages` referenced in `client.chat.completions.create(…, messages=messages, …)` is never assigned. It should be:
   ```python
   messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history
   ```
   This is the likely root cause of the NoneType crash reported during development.

2. **Tool results not fed back to the LLM:**
   After a tool executes, the result string is returned directly to the user (`"✅ Status: …"`) instead of being sent back to the LLM for a natural-language summary. A proper agentic loop would append the tool result as a `tool` role message and call the LLM again.

3. **Only the first tool call is handled:**
   `response_msg.tool_calls[0]` — if the LLM emits multiple parallel tool calls, subsequent ones are silently dropped.

4. **No error status codes from Trello:**
   `_request()` calls `response.json()` without checking `response.status_code`. A 401/404/429 will either raise an exception or return an error dict that downstream code tries to subscript as a list.

## Roadmap

### Phase 1 — Stabilization
- [x] Fix `messages` variable bug in `process_user_message`
- [ ] Add HTTP status checking to `_request()`
- [ ] Register `add_comment` as an LLM tool
- [ ] Verify `.env` loading order (module-level `load_dotenv()` in `trello_utils.py` but not `agent_logic.py`)

### Phase 2 — Expanded Capabilities
- [ ] **Read board** tool — let the agent see all cards on a board so it can summarize
- [ ] **Search cards** — find cards by keyword across boards
- [ ] **Date handling** — set `due` dates via natural language
- [ ] **Labels / checklists** — create and assign labels, add checklist items
- [ ] Wire tool results back into the LLM for a second completion (proper agentic loop)

### Phase 3 — Advanced Features
- [ ] Persistent memory (SQLite or Postgres) so history survives restarts
- [ ] Trello webhooks → push notifications to Telegram when cards change
- [ ] Automatic daily digest / prioritization ("Top 3 tasks for today")
- [ ] Voice-to-task (Telegram voice notes → transcription → card)
- [ ] Email-to-card bridge
- [ ] Dependency mapping / sub-task suggestions

## Running Locally

```bash
# Install dependencies
uv sync

# Set secrets in .env (see table above)

# Start the bot
uv run main.py
```

The bot uses **long-polling** (`run_polling()`), so it stays alive as long as the process runs.

## Deployment

Target: **Railway**, **Render**, or any VPS. Push to GitHub, connect the service, set env vars in the dashboard. The process runs `python main.py` continuously. No web server needed — polling mode doesn't require an inbound port.

## Code Conventions

- Formatted with Black-style defaults (visible in existing code).
- No type hints beyond `ContextTypes.DEFAULT_TYPE` from telegram-bot.
- All Trello name matching is **case-insensitive substring** — not true fuzzy/levenshtein.
