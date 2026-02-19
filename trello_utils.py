import os

import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("TRELLO_API_KEY")
TOKEN = os.getenv("TRELLO_TOKEN")
BASE_URL = "https://api.trello.com/1"


def _request(method, endpoint, params=None):
    if params is None:
        params = {}
    if not API_KEY or not TOKEN:
        raise RuntimeError("TRELLO_API_KEY or TRELLO_TOKEN is missing in environment.")
    params.update({"key": API_KEY, "token": TOKEN})
    response = requests.request(
        method, f"{BASE_URL}{endpoint}", params=params, timeout=20
    )
    if not response.ok:
        try:
            payload = response.json()
            detail = payload.get("message") or payload.get("error") or str(payload)
        except ValueError:
            detail = response.text or "unknown error"
        raise RuntimeError(f"Trello API {response.status_code} on {endpoint}: {detail}")

    try:
        return response.json()
    except ValueError as exc:
        if not response.text or not response.text.strip():
            return {}
        raise RuntimeError(
            f"Trello API returned non-JSON response on {endpoint}"
        ) from exc


def get_boards():
    """Returns a simplified list of boards."""
    data = _request("GET", "/members/me/boards", {"fields": "name,id,url"})
    if not isinstance(data, list):
        raise RuntimeError("Unexpected Trello response for boards list")
    return [f"{b['name']} (ID: {b['id']})" for b in data]


def get_board(board_id):
    return _request("GET", f"/boards/{board_id}")


def get_board_labels(board_id):
    data = _request("GET", f"/boards/{board_id}/labels")
    if not isinstance(data, list):
        raise RuntimeError("Unexpected Trello response for board labels")
    return data


def create_board_label(board_id, name, color=None):
    params = {"name": name}
    if color is not None:
        params["color"] = color
    return _request("POST", f"/boards/{board_id}/labels", params)


def get_lists(board_id):
    """Get all lists on a specific board."""
    data = _request("GET", f"/boards/{board_id}/lists")
    if not isinstance(data, list):
        raise RuntimeError("Unexpected Trello response for lists")
    return data


def get_list(list_id):
    return _request("GET", f"/lists/{list_id}")


def create_list(board_id, name, pos="bottom"):
    return _request("POST", "/lists", {"idBoard": board_id, "name": name, "pos": pos})


def update_list(list_id, name):
    return _request("PUT", f"/lists/{list_id}", {"name": name})


def archive_list(list_id):
    return _request("PUT", f"/lists/{list_id}/closed", {"value": "true"})


def get_cards_on_board(board_id):
    """Get open cards for a board with key fields."""
    data = _request(
        "GET",
        f"/boards/{board_id}/cards",
        {
            "fields": "name,idList,due,url,desc,idShort",
            "filter": "open",
        },
    )
    if not isinstance(data, list):
        raise RuntimeError("Unexpected Trello response for cards")
    return data


def get_card(card_id):
    return _request("GET", f"/cards/{card_id}")


def get_cards_in_list(list_id):
    data = _request("GET", f"/lists/{list_id}/cards")
    if not isinstance(data, list):
        raise RuntimeError("Unexpected Trello response for list cards")
    return data


def update_card(card_id, **kwargs):
    if not kwargs:
        raise RuntimeError("No update fields provided for card update")
    return _request("PUT", f"/cards/{card_id}", kwargs)


def delete_card(card_id):
    return _request("DELETE", f"/cards/{card_id}")


def find_board_id(board_name_query):
    """Fuzzy search for a board ID by name."""
    try:
        boards = _request("GET", "/members/me/boards", {"fields": "name,id"})
    except Exception:
        return None, None
    board_name_query = board_name_query.lower()
    if boards and isinstance(boards, list):
        for b in boards:
            if board_name_query in b["name"].lower():
                return b["id"], b["name"]
    return None, None


def find_list_id_by_board_and_name(board_id, list_name_query):
    lists = get_lists(board_id)
    target = list_name_query.lower()
    for item in lists:
        if target in item.get("name", "").lower():
            return item.get("id"), item.get("name")
    return None, None


def find_list_id(board_id, list_name_query="To Do"):
    """Fuzzy search for a list ID on a board."""
    try:
        lists = get_lists(board_id)
    except Exception:
        return None
    if not lists:
        return None

    # Try exact match first, then partial
    for l in lists:
        if list_name_query.lower() in l["name"].lower():
            return l["id"]

    # Default to first list if not found
    return lists[0]["id"]


def create_card(board_name, list_name, title, desc=""):
    board_id, real_name = find_board_id(board_name)
    if not board_id:
        return f"Error: Couldn't find board '{board_name}'"

    list_id = find_list_id(board_id, list_name)
    if not list_id:
        return f"Error: Couldn't find list '{list_name}' on board '{real_name}'"

    try:
        card = _request(
            "POST", "/cards", {"idList": list_id, "name": title, "desc": desc}
        )
    except Exception as exc:
        return f"Error creating card: {exc}"
    return (
        f"Card created on '{real_name}' in list '{list_name}': {card.get('shortUrl')}"
    )


def move_card(card_short_id, list_name, board_name=None):
    """Moves a card to a different list (and optionally different board)."""
    # 1. Resolve Card ID from Short ID (e.g., 'C2x9')
    try:
        card = _request("GET", f"/cards/{card_short_id}")
    except Exception as exc:
        return f"Error: Card lookup failed. {exc}"
    if "id" not in card:
        return "Error: Card not found."

    # 2. Determine target board
    target_board_id = card["idBoard"]
    if board_name:
        bid, _ = find_board_id(board_name)
        if bid:
            target_board_id = bid

    # 3. Find target list
    target_list_id = find_list_id(target_board_id, list_name)
    if not target_list_id:
        return f"Error: Could not find list '{list_name}'."

    try:
        _request(
            "PUT",
            f"/cards/{card['id']}",
            {"idList": target_list_id, "idBoard": target_board_id},
        )
    except Exception as exc:
        return f"Error: Failed moving card. {exc}"
    return f"Moved card to list '{list_name}'."


def add_comment(card_short_id, comment_text):
    """Adds a comment to a card."""
    try:
        card = _request("GET", f"/cards/{card_short_id}")
    except Exception as exc:
        return f"Error: Card lookup failed. {exc}"
    if "id" not in card:
        return "Error: Card not found."

    try:
        _request(
            "POST", f"/cards/{card['id']}/actions/comments", {"text": comment_text}
        )
    except Exception as exc:
        return f"Error: Could not add comment. {exc}"
    return "Comment added."


def get_checklist(checklist_id):
    return _request("GET", f"/checklists/{checklist_id}")


def get_card_checklists(card_id):
    data = _request("GET", f"/cards/{card_id}/checklists")
    if not isinstance(data, list):
        raise RuntimeError("Unexpected Trello response for card checklists")
    return data


def create_checklist(card_id, name, pos=None):
    params = {"idCard": card_id, "name": name}
    if pos is not None:
        params["pos"] = pos
    return _request("POST", "/checklists", params)


def update_checklist(checklist_id, name=None, pos=None):
    params = {}
    if name is not None:
        params["name"] = name
    if pos is not None:
        params["pos"] = pos
    if not params:
        raise RuntimeError("No fields provided for checklist update")
    return _request("PUT", f"/checklists/{checklist_id}", params)


def delete_checklist(checklist_id):
    return _request("DELETE", f"/checklists/{checklist_id}")


def add_checkitem(checklist_id, name, checked=False, pos=None):
    params = {"name": name, "checked": str(checked).lower()}
    if pos is not None:
        params["pos"] = pos
    return _request("POST", f"/checklists/{checklist_id}/checkItems", params)


def update_checkitem(checklist_id, checkitem_id, name=None, checked=None, pos=None):
    params = {}
    if name is not None:
        params["name"] = name
    if checked is not None:
        params["state"] = "complete" if checked else "incomplete"
    if pos is not None:
        params["pos"] = pos
    if not params:
        raise RuntimeError("No fields provided for checkitem update")
    return _request(
        "PUT",
        f"/checklists/{checklist_id}/checkItems/{checkitem_id}",
        params,
    )


def delete_checkitem(checklist_id, checkitem_id):
    return _request("DELETE", f"/checklists/{checklist_id}/checkItems/{checkitem_id}")


def search_cards(query, board_id=None):
    params = {"query": query, "modelTypes": "cards"}
    if board_id:
        params["idBoards"] = board_id
    data = _request("GET", "/search", params)
    cards = data.get("cards") if isinstance(data, dict) else None
    if cards is None:
        return []
    return cards


def get_lists_by_board_name(board_name):
    """Return list names for a board by fuzzy board-name lookup."""
    board_id, real_name = find_board_id(board_name)
    if not board_id:
        return f"Error: Couldn't find board '{board_name}'"

    try:
        lists = get_lists(board_id)
    except Exception as exc:
        return f"Error getting lists for '{real_name}': {exc}"

    if not lists:
        return f"Board '{real_name}' has no lists."

    list_names = [item.get("name", "(unnamed)") for item in lists]
    return f"Lists on '{real_name}': " + ", ".join(list_names)


def get_board_tasks(board_name, limit=50):
    """Return grouped open tasks for a board, grouped by list."""
    board_id, real_name = find_board_id(board_name)
    if not board_id:
        return f"Error: Couldn't find board '{board_name}'"

    try:
        lists = get_lists(board_id)
        cards = get_cards_on_board(board_id)
    except Exception as exc:
        return f"Error getting board details for '{real_name}': {exc}"

    if not cards:
        return f"No open cards found on '{real_name}'."

    list_name_by_id = {item.get("id"): item.get("name", "Unknown") for item in lists}
    grouped = {}
    for card in cards[: max(1, limit)]:
        list_name = list_name_by_id.get(card.get("idList"), "Unknown")
        grouped.setdefault(list_name, []).append(card)

    lines = [f"Open tasks on '{real_name}':"]
    for list_name, list_cards in grouped.items():
        lines.append(f"- {list_name}")
        for card in list_cards:
            due_value = card.get("due")
            due_suffix = f" (due: {due_value})" if due_value else ""
            lines.append(f"  - {card.get('name', '(untitled)')}{due_suffix}")

    return "\n".join(lines)
