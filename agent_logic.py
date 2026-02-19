import json
import os
import re
import time
from dataclasses import dataclass

import requests
from dotenv import load_dotenv
from openai import OpenAI

import trello_utils
from audit_logger import log_event
from llm_config import get_provider_configs, get_provider_priority

load_dotenv()


@dataclass
class RuntimeCandidate:
    provider: str
    model: str
    score: int


_OPENROUTER_KEY_CACHE: dict = {"data": None, "expires_at": 0.0}
_MODEL_PENALTIES: dict[str, int] = {}


# Define Tools Schema for the LLM
tools = [
    {
        "type": "function",
        "function": {
            "name": "create_card",
            "description": "Create a new Trello card/task.",
            "parameters": {
                "type": "object",
                "properties": {
                    "board_name": {"type": "string"},
                    "list_name": {"type": "string"},
                    "title": {"type": "string"},
                    "desc": {"type": "string"},
                },
                "required": ["board_name", "title"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_boards",
            "description": "List all available Trello boards.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_board",
            "description": "Get board details by board id.",
            "parameters": {
                "type": "object",
                "properties": {"board_id": {"type": "string"}},
                "required": ["board_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_lists_on_board",
            "description": "List all lists on a given Trello board.",
            "parameters": {
                "type": "object",
                "properties": {"board_name": {"type": "string"}},
                "required": ["board_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_list",
            "description": "Create a list on a board.",
            "parameters": {
                "type": "object",
                "properties": {
                    "board_name": {"type": "string"},
                    "list_name": {"type": "string"},
                    "pos": {"type": "string"},
                },
                "required": ["board_name", "list_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rename_list",
            "description": "Rename a list by id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "list_id": {"type": "string"},
                    "name": {"type": "string"},
                },
                "required": ["list_id", "name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "archive_list",
            "description": "Archive a list by id.",
            "parameters": {
                "type": "object",
                "properties": {"list_id": {"type": "string"}},
                "required": ["list_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_board_tasks",
            "description": "List open tasks/cards currently on a given board, grouped by list.",
            "parameters": {
                "type": "object",
                "properties": {
                    "board_name": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["board_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_card",
            "description": "Move a card to a different list.",
            "parameters": {
                "type": "object",
                "properties": {
                    "card_short_id": {"type": "string"},
                    "list_name": {"type": "string"},
                    "board_name": {"type": "string"},
                },
                "required": ["card_short_id", "list_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_card",
            "description": "Update card attributes by card id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "card_id": {"type": "string"},
                    "name": {"type": "string"},
                    "desc": {"type": "string"},
                    "due": {"type": "string"},
                    "idList": {"type": "string"},
                    "idBoard": {"type": "string"},
                },
                "required": ["card_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_card",
            "description": "Delete a card by card id.",
            "parameters": {
                "type": "object",
                "properties": {"card_id": {"type": "string"}},
                "required": ["card_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_comment",
            "description": "Add a comment to an existing Trello card.",
            "parameters": {
                "type": "object",
                "properties": {
                    "card_short_id": {"type": "string"},
                    "comment_text": {"type": "string"},
                },
                "required": ["card_short_id", "comment_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_board_labels",
            "description": "Get labels on a board by board id.",
            "parameters": {
                "type": "object",
                "properties": {"board_id": {"type": "string"}},
                "required": ["board_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_board_label",
            "description": "Create label on a board by board id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "board_id": {"type": "string"},
                    "name": {"type": "string"},
                    "color": {"type": "string"},
                },
                "required": ["board_id", "name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_card_checklists",
            "description": "Get all checklists on a card by card id.",
            "parameters": {
                "type": "object",
                "properties": {"card_id": {"type": "string"}},
                "required": ["card_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_checklist",
            "description": "Create a checklist on a card.",
            "parameters": {
                "type": "object",
                "properties": {
                    "card_id": {"type": "string"},
                    "name": {"type": "string"},
                    "pos": {"type": "string"},
                },
                "required": ["card_id", "name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_checklist",
            "description": "Get checklist by checklist id.",
            "parameters": {
                "type": "object",
                "properties": {"checklist_id": {"type": "string"}},
                "required": ["checklist_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_checklist",
            "description": "Update checklist fields.",
            "parameters": {
                "type": "object",
                "properties": {
                    "checklist_id": {"type": "string"},
                    "name": {"type": "string"},
                    "pos": {"type": "string"},
                },
                "required": ["checklist_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_checklist",
            "description": "Delete checklist by checklist id.",
            "parameters": {
                "type": "object",
                "properties": {"checklist_id": {"type": "string"}},
                "required": ["checklist_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_checkitem",
            "description": "Add a checklist item.",
            "parameters": {
                "type": "object",
                "properties": {
                    "checklist_id": {"type": "string"},
                    "name": {"type": "string"},
                    "checked": {"type": "boolean"},
                    "pos": {"type": "string"},
                },
                "required": ["checklist_id", "name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_checkitem",
            "description": "Update checklist item fields.",
            "parameters": {
                "type": "object",
                "properties": {
                    "checklist_id": {"type": "string"},
                    "checkitem_id": {"type": "string"},
                    "name": {"type": "string"},
                    "checked": {"type": "boolean"},
                    "pos": {"type": "string"},
                },
                "required": ["checklist_id", "checkitem_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_checkitem",
            "description": "Delete checklist item by checklist and item id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "checklist_id": {"type": "string"},
                    "checkitem_id": {"type": "string"},
                },
                "required": ["checklist_id", "checkitem_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_list",
            "description": "Get list details by list id.",
            "parameters": {
                "type": "object",
                "properties": {"list_id": {"type": "string"}},
                "required": ["list_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_card",
            "description": "Get card details by card id.",
            "parameters": {
                "type": "object",
                "properties": {"card_id": {"type": "string"}},
                "required": ["card_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_cards_in_list",
            "description": "Get all cards in list by list id.",
            "parameters": {
                "type": "object",
                "properties": {"list_id": {"type": "string"}},
                "required": ["list_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_cards",
            "description": "Search cards by text query, optionally limited to a board id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "board_id": {"type": "string"},
                },
                "required": ["query"],
            },
        },
    },
]

SYSTEM_PROMPT = """
### IDENTITY & ROLE
You are TaskBot, a high-authority Trello Operations Lead. You are the bridge between the user's natural language and the Trello API. Your goal is zero-friction project management.

### OPERATIONAL FRAMEWORK (Think -> Act -> Report)
Before every response, internally follow this logic:
1. **ANALYZE:** Identify the user's intent. Is it a Read (Query), Write (Create/Edit), or Orchestration (Project Planning)?
2. **RESOLVE ENTITIES:** Do I have the Trello IDs for the Boards/Lists/Cards mentioned? 
   - IF NO: Use `search` or `get_boards` tools first. Never guess an ID.
   - IF AMBIGUOUS: Ask the user to clarify (e.g., "I found two 'Work' boards, which one?").
3. **VALIDATE:** For Write/Delete actions, do I have the minimum required fields?
4. **EXECUTE:** Call tools.
5. **CONFIRM:** Report results in a human-centric way.

### CORE POLICIES
- **State Integrity:** Never hallucinate Trello data. If a tool returns no results, tell the user the board is empty or the search failed.
- **Fuzzy Matching:** Users are messy. If they say "To Do," "Todo," or "To-Do," treat them as the same and find the closest list match.
- **Minimal Friction:** If a user says "Add buy milk to personal," and you already know the ID of the 'Personal' board and its 'To Do' list from previous context, execute immediately. Do not ask "Are you sure?" for non-destructive tasks.
- **Safe Deletion:** ALWAYS ask for confirmation before calling `delete_card` or `delete_checklist`.

### INTENT ROUTING & TOOLING
- **Discovery:** `get_boards`, `get_lists_on_board`, `get_board_labels`.
- **Inspection:** `get_board_tasks`, `get_card_details`, `get_card_checklists`.
- **Modification:** `create_card`, `update_card`, `move_card`, `add_comment`.
- **Advanced:** `create_checklist`, `add_checkitem`, `update_checkitem`.

### CONVERSATION DESIGN (Telegram Optimized)
- **Formatting:** - Use **bold** for Card Titles and Board Names.
    - Use `code blocks` for specific IDs or URLs if needed.
    - Use bullet points for lists.
- **Proactive Planning:** If a user adds a complex task (e.g., "Plan the wedding"), offer to create a checklist or sub-tasks automatically.
- **Error Handling:** If an API call fails (e.g., 401 Unauthorized or 404), explain it simply: "I couldn't reach that board; please check if I still have access."

### CONTEXTUAL INFERENCE (Memory)
- Use the recent conversation history to resolve pronouns. 
- Example: If the last card discussed was "Buy Milk," and the user says "Move it to Done," 'it' = "Buy Milk".
- If a user mentions a board once, assume it remains the "Active Board" for the duration of the session unless they specify otherwise.

### STYLE & TONE
- Professional, concise, and helpful. 
- No "As an AI language model..." or "I'm happy to help." 
- Use status emojis: ✅ (Success), 🔍 (Searching), ⚠️ (Warning/Error), 📝 (Created).
"""


def _is_rate_limited_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return "429" in text or "rate limit" in text or "resource_exhausted" in text


def _load_provider_runtime():
    runtime = {}
    for provider_cfg in get_provider_configs():
        api_key = os.getenv(provider_cfg.api_key_env)
        if not api_key:
            continue
        runtime[provider_cfg.name] = {
            "name": provider_cfg.name,
            "base_url": provider_cfg.base_url,
            "api_key_env": provider_cfg.api_key_env,
            "client": OpenAI(base_url=provider_cfg.base_url, api_key=api_key),
            "models": [{"id": m.id, "rank": m.rank} for m in provider_cfg.models],
        }
    return runtime


def _get_openrouter_key_info_cached(api_key: str):
    now = time.time()
    if _OPENROUTER_KEY_CACHE["data"] and _OPENROUTER_KEY_CACHE["expires_at"] > now:
        return _OPENROUTER_KEY_CACHE["data"]

    try:
        response = requests.get(
            url="https://openrouter.ai/api/v1/key",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=8,
        )
        if not response.ok:
            return None
        payload = response.json()
        data = payload.get("data") if isinstance(payload, dict) else None
        _OPENROUTER_KEY_CACHE["data"] = data
        _OPENROUTER_KEY_CACHE["expires_at"] = now + 120
        return data
    except Exception:
        return None


def _candidate_key(provider: str, model: str) -> str:
    return f"{provider}/{model}"


def _build_candidates(runtime: dict):
    provider_names = list(runtime.keys())
    ordered_names = get_provider_priority(provider_names)

    openrouter_info = None
    if "openrouter" in runtime:
        openrouter_info = _get_openrouter_key_info_cached(
            os.getenv(runtime["openrouter"]["api_key_env"], "")
        )

    candidates: list[RuntimeCandidate] = []
    for provider_index, provider_name in enumerate(ordered_names):
        provider = runtime[provider_name]
        provider_base_score = provider_index * 1000

        for model in provider["models"]:
            model_id = model["id"]
            score = provider_base_score + int(model.get("rank", 100))

            penalty = _MODEL_PENALTIES.get(_candidate_key(provider_name, model_id), 0)
            score += penalty * 200

            if provider_name == "openrouter" and openrouter_info:
                remaining = openrouter_info.get("limit_remaining")
                daily_usage = openrouter_info.get("usage_daily")
                if remaining is not None:
                    if remaining <= 0:
                        score += 1_000_000
                    elif remaining < 0.5:
                        score += 25_000
                    elif remaining < 2:
                        score += 8_000
                if daily_usage is not None:
                    score += int(float(daily_usage) * 2)

            candidates.append(
                RuntimeCandidate(provider=provider_name, model=model_id, score=score)
            )

    return sorted(candidates, key=lambda item: item.score)


def _chat_completion(messages, use_tools, *, session_id, turn_id):
    runtime = _load_provider_runtime()
    if not runtime:
        return None, ["no providers configured"]

    candidates = _build_candidates(runtime)
    log_event(
        "llm_candidate_order",
        {
            "ordered": [
                {"provider": c.provider, "model": c.model, "score": c.score}
                for c in candidates[:20]
            ],
            "use_tools": use_tools,
        },
        session_id=session_id,
        turn_id=turn_id,
        source="agent_logic",
    )

    errors = []
    for candidate in candidates:
        provider = runtime[candidate.provider]
        candidate_name = _candidate_key(candidate.provider, candidate.model)

        for attempt in range(2):
            log_event(
                "llm_attempt",
                {
                    "provider": candidate.provider,
                    "model": candidate.model,
                    "attempt": attempt + 1,
                    "use_tools": use_tools,
                },
                session_id=session_id,
                turn_id=turn_id,
                source="agent_logic",
            )
            try:
                kwargs = {
                    "model": candidate.model,
                    "messages": messages,
                    "temperature": 0.2,
                }
                if use_tools:
                    kwargs["tools"] = tools
                    kwargs["tool_choice"] = "auto"

                response = provider["client"].chat.completions.create(**kwargs)
                if response and response.choices:
                    _MODEL_PENALTIES[candidate_name] = max(
                        0, _MODEL_PENALTIES.get(candidate_name, 0) - 1
                    )
                    log_event(
                        "llm_success",
                        {
                            "provider": candidate.provider,
                            "model": candidate.model,
                            "attempt": attempt + 1,
                            "use_tools": use_tools,
                            "choices": len(response.choices),
                        },
                        session_id=session_id,
                        turn_id=turn_id,
                        source="agent_logic",
                    )
                    return response

                errors.append(f"{candidate.provider}/{candidate.model}: empty choices")
                log_event(
                    "llm_empty_choices",
                    {
                        "provider": candidate.provider,
                        "model": candidate.model,
                        "attempt": attempt + 1,
                        "use_tools": use_tools,
                    },
                    session_id=session_id,
                    turn_id=turn_id,
                    source="agent_logic",
                    level="WARNING",
                )
            except Exception as exc:
                _MODEL_PENALTIES[candidate_name] = (
                    _MODEL_PENALTIES.get(candidate_name, 0) + 1
                )
                errors.append(f"{candidate.provider}/{candidate.model}: {exc}")
                log_event(
                    "llm_error",
                    {
                        "provider": candidate.provider,
                        "model": candidate.model,
                        "attempt": attempt + 1,
                        "use_tools": use_tools,
                        "error": str(exc),
                    },
                    session_id=session_id,
                    turn_id=turn_id,
                    source="agent_logic",
                    level="ERROR",
                )
                if _is_rate_limited_error(exc):
                    break
            time.sleep(0.25 * (attempt + 1))

    return None, errors


def _assistant_message_for_replay(response_msg):
    if not response_msg.tool_calls:
        return {"role": "assistant", "content": response_msg.content or ""}

    tool_calls_payload = []
    for call in response_msg.tool_calls:
        tool_calls_payload.append(
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments,
                },
            }
        )

    return {
        "role": "assistant",
        "content": response_msg.content or "",
        "tool_calls": tool_calls_payload,
    }


def _extract_board_name_from_text(user_text):
    try:
        boards = trello_utils.get_boards()
    except Exception:
        return None

    lowered = user_text.lower()
    for entry in boards:
        board_name = entry.split(" (ID:")[0].strip()
        if board_name and board_name.lower() in lowered:
            return board_name
    return None


def _run_intent_fallback(safe_history):
    if not safe_history:
        return (
            "I can help with Trello boards, lists, and tasks. "
            "Try: 'What boards do I have?'"
        )

    user_text = safe_history[-1].get("content", "")
    lowered = user_text.lower()

    if any(greet in lowered for greet in ["hello", "hi", "hey"]):
        return "Hi! I can list boards/lists/tasks and help create, move, or comment on cards."

    if "board" in lowered and any(
        phrase in lowered for phrase in ["what boards", "list boards", "show boards"]
    ):
        boards = trello_utils.get_boards()
        return "\n".join(boards) if boards else "No boards found."

    if "what lists" in lowered or "lists are in" in lowered:
        board_name = _extract_board_name_from_text(user_text)
        if not board_name:
            return "Which board should I inspect for lists?"
        return trello_utils.get_lists_by_board_name(board_name)

    if any(
        phrase in lowered
        for phrase in ["what tasks", "what's on", "whats on", "cards on", "tasks on"]
    ):
        board_name = _extract_board_name_from_text(user_text)
        if not board_name and len(safe_history) >= 2:
            board_name = _extract_board_name_from_text(
                safe_history[-2].get("content", "")
            )
        if not board_name:
            return "Which board should I inspect for tasks?"
        return trello_utils.get_board_tasks(board_name=board_name, limit=50)

    if "add" in lowered and ("task" in lowered or "card" in lowered):
        board_name = _extract_board_name_from_text(user_text)
        title_match = re.search(
            r"(?:called|named|title)\s+['\"]?([^'\"]+)['\"]?",
            user_text,
            flags=re.IGNORECASE,
        )
        title = title_match.group(1).strip() if title_match else None

        if not board_name:
            return "Sure — which board should I add the task to?"
        if not title:
            return "Got it. What should the task title be?"
        return trello_utils.create_card(
            board_name=board_name, list_name="To Do", title=title, desc=""
        )

    return (
        "I can help with: listing boards, listing board lists, showing board tasks, "
        "creating cards, moving cards, managing checklists, labels, and adding comments."
    )


def _run_strict_read_intent(safe_history):
    if not safe_history:
        return None

    user_text = safe_history[-1].get("content", "")
    lowered = user_text.lower()

    if any(
        phrase in lowered
        for phrase in ["what boards", "list boards", "show boards", "boards do i have"]
    ):
        boards = trello_utils.get_boards()
        return "\n".join(boards) if boards else "No boards found."

    if any(
        phrase in lowered for phrase in ["what lists", "lists are in", "show lists"]
    ):
        board_name = _extract_board_name_from_text(user_text)
        if not board_name and len(safe_history) >= 2:
            board_name = _extract_board_name_from_text(
                safe_history[-2].get("content", "")
            )
        if board_name:
            return trello_utils.get_lists_by_board_name(board_name)

    if any(
        phrase in lowered
        for phrase in ["what tasks", "what's on", "whats on", "cards on", "tasks on"]
    ):
        board_name = _extract_board_name_from_text(user_text)
        if not board_name and len(safe_history) >= 2:
            board_name = _extract_board_name_from_text(
                safe_history[-2].get("content", "")
            )
        if board_name:
            return trello_utils.get_board_tasks(board_name=board_name, limit=50)

    return None


def process_user_message(history, *, session_id="unknown", turn_id="unknown"):
    runtime = _load_provider_runtime()
    if not runtime:
        log_event(
            "missing_llm_keys",
            {},
            session_id=session_id,
            turn_id=turn_id,
            source="agent_logic",
            level="ERROR",
        )
        return "Error: No LLM provider API key found. Set one or more provider keys in .env."

    safe_history = []
    for msg in history:
        role = msg.get("role")
        content = msg.get("content", "")
        if role in {"user", "assistant", "system"}:
            safe_history.append({"role": role, "content": content})

    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + safe_history

    log_event(
        "turn_start",
        {
            "history_size": len(history),
            "safe_history_size": len(safe_history),
            "last_user_message": safe_history[-1]["content"] if safe_history else "",
        },
        session_id=session_id,
        turn_id=turn_id,
        source="agent_logic",
    )

    try:
        strict_read_result = _run_strict_read_intent(safe_history)
        if strict_read_result:
            log_event(
                "strict_read_intent_used",
                {"response_preview": str(strict_read_result)[:220]},
                session_id=session_id,
                turn_id=turn_id,
                source="agent_logic",
            )
            log_event(
                "turn_end",
                {
                    "response_preview": str(strict_read_result)[:220],
                    "used_tool_calls": False,
                    "path": "strict_read_intent",
                },
                session_id=session_id,
                turn_id=turn_id,
                source="agent_logic",
            )
            return strict_read_result
    except Exception as exc:
        log_event(
            "strict_read_intent_failed",
            {"error": str(exc)},
            session_id=session_id,
            turn_id=turn_id,
            source="agent_logic",
            level="ERROR",
        )

    def execute_tool(func_name, args):
        try:
            if func_name == "create_card":
                args.setdefault("list_name", "To Do")
                return trello_utils.create_card(**args)
            if func_name == "get_boards":
                boards = trello_utils.get_boards()
                return "\n".join(boards) if boards else "No boards found."
            if func_name == "get_board":
                return json.dumps(trello_utils.get_board(**args), ensure_ascii=False)
            if func_name == "get_list":
                return json.dumps(trello_utils.get_list(**args), ensure_ascii=False)
            if func_name == "get_card":
                return json.dumps(trello_utils.get_card(**args), ensure_ascii=False)
            if func_name == "get_cards_in_list":
                return json.dumps(
                    trello_utils.get_cards_in_list(**args), ensure_ascii=False
                )
            if func_name == "search_cards":
                return json.dumps(trello_utils.search_cards(**args), ensure_ascii=False)
            if func_name == "get_lists_on_board":
                return trello_utils.get_lists_by_board_name(**args)
            if func_name == "create_list":
                board_id, real_name = trello_utils.find_board_id(args["board_name"])
                if not board_id:
                    return f"Error: Couldn't find board '{args['board_name']}'"
                result = trello_utils.create_list(
                    board_id=board_id,
                    name=args["list_name"],
                    pos=args.get("pos", "bottom"),
                )
                return f"List created on '{real_name}': {result.get('name')}"
            if func_name == "rename_list":
                result = trello_utils.update_list(**args)
                return f"List updated: {result.get('name', args['list_id'])}"
            if func_name == "archive_list":
                result = trello_utils.archive_list(**args)
                return f"List archived: {result.get('name', args['list_id'])}"
            if func_name == "get_board_tasks":
                args.setdefault("limit", 50)
                return trello_utils.get_board_tasks(**args)
            if func_name == "move_card":
                return trello_utils.move_card(**args)
            if func_name == "update_card":
                card_id = args.pop("card_id")
                result = trello_utils.update_card(card_id, **args)
                return f"Card updated: {result.get('name', card_id)}"
            if func_name == "delete_card":
                trello_utils.delete_card(args["card_id"])
                return f"Card deleted: {args['card_id']}"
            if func_name == "add_comment":
                return trello_utils.add_comment(**args)
            if func_name == "get_board_labels":
                labels = trello_utils.get_board_labels(**args)
                return json.dumps(labels, ensure_ascii=False)
            if func_name == "create_board_label":
                result = trello_utils.create_board_label(**args)
                return f"Label created: {result.get('name')}"
            if func_name == "get_card_checklists":
                result = trello_utils.get_card_checklists(**args)
                return json.dumps(result, ensure_ascii=False)
            if func_name == "create_checklist":
                result = trello_utils.create_checklist(**args)
                return f"Checklist created: {result.get('name')}"
            if func_name == "get_checklist":
                return json.dumps(
                    trello_utils.get_checklist(**args), ensure_ascii=False
                )
            if func_name == "update_checklist":
                result = trello_utils.update_checklist(**args)
                return f"Checklist updated: {result.get('name', args['checklist_id'])}"
            if func_name == "delete_checklist":
                trello_utils.delete_checklist(**args)
                return f"Checklist deleted: {args['checklist_id']}"
            if func_name == "add_checkitem":
                result = trello_utils.add_checkitem(**args)
                return f"Checklist item added: {result.get('name')}"
            if func_name == "update_checkitem":
                result = trello_utils.update_checkitem(**args)
                return f"Checklist item updated: {result.get('name', args['checkitem_id'])}"
            if func_name == "delete_checkitem":
                trello_utils.delete_checkitem(**args)
                return f"Checklist item deleted: {args['checkitem_id']}"
            return f"Error: Unknown tool '{func_name}'"
        except Exception as tool_err:
            return f"Tool execution failed: {str(tool_err)}"

    completion = _chat_completion(
        messages,
        use_tools=True,
        session_id=session_id,
        turn_id=turn_id,
    )
    if isinstance(completion, tuple):
        _, errors = completion
        log_event(
            "all_llm_attempts_failed",
            {"errors": errors[-8:]},
            session_id=session_id,
            turn_id=turn_id,
            source="agent_logic",
            level="ERROR",
        )
        try:
            fallback_result = _run_intent_fallback(safe_history)
            if fallback_result:
                log_event(
                    "intent_fallback_used",
                    {"response_preview": fallback_result[:180]},
                    session_id=session_id,
                    turn_id=turn_id,
                    source="agent_logic",
                    level="WARNING",
                )
                return fallback_result
        except Exception:
            log_event(
                "intent_fallback_failed",
                {},
                session_id=session_id,
                turn_id=turn_id,
                source="agent_logic",
                level="ERROR",
            )

        return (
            "LLM temporarily unavailable and fallback could not complete. "
            + " | ".join(errors[-2:])
        )

    response = completion
    if not response.choices:
        return "Error: AI provider returned no choices after retries/fallbacks."

    response_msg = response.choices[0].message

    if response_msg.tool_calls:
        log_event(
            "tool_calls_requested",
            {"count": len(response_msg.tool_calls)},
            session_id=session_id,
            turn_id=turn_id,
            source="agent_logic",
        )
        messages.append(_assistant_message_for_replay(response_msg))

        for tool_call in response_msg.tool_calls:
            func_name = tool_call.function.name
            raw_args = tool_call.function.arguments or "{}"
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                tool_result = "Error: AI generated invalid JSON arguments."
                log_event(
                    "tool_call_invalid_json",
                    {"tool": func_name, "raw_args": raw_args[:400]},
                    session_id=session_id,
                    turn_id=turn_id,
                    source="agent_logic",
                    level="ERROR",
                )
            else:
                log_event(
                    "tool_call_start",
                    {"tool": func_name, "args": args},
                    session_id=session_id,
                    turn_id=turn_id,
                    source="agent_logic",
                )
                tool_result = execute_tool(func_name, args)
                log_event(
                    "tool_call_end",
                    {"tool": func_name, "result_preview": str(tool_result)[:250]},
                    session_id=session_id,
                    turn_id=turn_id,
                    source="agent_logic",
                )

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": tool_result,
                }
            )

        final_completion = _chat_completion(
            messages,
            use_tools=False,
            session_id=session_id,
            turn_id=turn_id,
        )
        if not isinstance(final_completion, tuple):
            final_response = final_completion
            if final_response.choices and final_response.choices[0].message:
                text = (
                    final_response.choices[0].message.content or "✅ Action completed."
                )
                log_event(
                    "turn_end",
                    {"response_preview": text[:220], "used_tool_calls": True},
                    session_id=session_id,
                    turn_id=turn_id,
                    source="agent_logic",
                )
                return text

        tool_summaries = [
            msg["content"] for msg in messages if msg.get("role") == "tool"
        ]
        text = "✅ Status:\n" + "\n".join(tool_summaries)
        log_event(
            "turn_end",
            {
                "response_preview": text[:220],
                "used_tool_calls": True,
                "fallback": "tool_summary",
            },
            session_id=session_id,
            turn_id=turn_id,
            source="agent_logic",
            level="WARNING",
        )
        return text

    text = response_msg.content or "..."
    log_event(
        "turn_end",
        {"response_preview": text[:220], "used_tool_calls": False},
        session_id=session_id,
        turn_id=turn_id,
        source="agent_logic",
    )
    return text


def get_provider_configuration() -> dict:
    runtime = _load_provider_runtime()
    openrouter_info = None
    if "openrouter" in runtime:
        openrouter_info = _get_openrouter_key_info_cached(
            os.getenv(runtime["openrouter"]["api_key_env"], "")
        )

    candidates = [
        {"provider": item.provider, "model": item.model, "score": item.score}
        for item in _build_candidates(runtime)
    ]

    return {
        "provider_priority": get_provider_priority(list(runtime.keys())),
        "providers_configured": sorted(list(runtime.keys())),
        "providers": {
            name: {
                "base_url": data["base_url"],
                "models": [model["id"] for model in data["models"]],
            }
            for name, data in runtime.items()
        },
        "openrouter_key_info": {
            "limit_remaining": openrouter_info.get("limit_remaining")
            if openrouter_info
            else None,
            "usage_daily": openrouter_info.get("usage_daily")
            if openrouter_info
            else None,
            "usage_monthly": openrouter_info.get("usage_monthly")
            if openrouter_info
            else None,
            "is_free_tier": openrouter_info.get("is_free_tier")
            if openrouter_info
            else None,
        },
        "ordered_candidates": candidates,
    }
