import logging
import os
from collections import deque

from dotenv import load_dotenv
from telegram import Update
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from agent_logic import get_provider_configuration, process_user_message
from audit_logger import get_health_snapshot, log_event, new_turn_id

load_dotenv()

# Memory storage (simple dictionary for local use)
# Format: {chat_id: [{"role": "user", "content": "..."}]}
user_memory = {}
seen_update_ids = set()
seen_update_queue = deque()


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    user_memory[chat_id] = []
    log_event(
        "chat_start",
        {},
        session_id=str(chat_id),
        turn_id=new_turn_id(),
        source="telegram",
    )
    await context.bot.send_message(
        chat_id=chat_id, text="Trello Agent Online. What needs doing?"
    )


async def health(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    turn_id = new_turn_id()

    log_event(
        "health_command",
        {},
        session_id=str(chat_id),
        turn_id=turn_id,
        source="telegram",
    )

    config = get_provider_configuration()
    snapshot = get_health_snapshot(error_limit=10)

    provider_lines = []
    provider_names = config.get("providers_configured", [])
    if not provider_names:
        provider_names = list(snapshot.get("provider_stats", {}).keys())

    for provider_name in provider_names:
        stats = snapshot["provider_stats"].get(provider_name)
        configured = provider_name in set(config.get("providers_configured", []))
        status_icon = "✅" if configured else "❌"
        if not stats:
            provider_lines.append(
                f"- {provider_name}: {status_icon} configured={configured}, no recent traffic"
            )
            continue

        provider_lines.append(
            "- "
            f"{provider_name}: {status_icon} configured={configured}, "
            f"attempts={stats['attempts']}, successes={stats['successes']}, errors={stats['errors']}, "
            f"last_success={stats['last_success_at'] or 'n/a'}"
        )

    recent_errors = snapshot.get("recent_error_events", [])[:10]
    if recent_errors:
        recent_error_lines = [
            "- "
            f"{item['timestamp']} | {item['event_type']} | "
            f"{str(item.get('payload', {}).get('error', 'no payload'))[:120]}"
            for item in recent_errors
        ]
    else:
        recent_error_lines = ["- none"]

    error_count_lines = [
        f"- {event_type}: {count}"
        for event_type, count in snapshot.get("error_counts_last_hour", {}).items()
    ]
    if not error_count_lines:
        error_count_lines = ["- none"]

    message = (
        "TaskBot Health\n"
        f"Provider priority: {config['provider_priority']}\n"
        f"Total audit events: {snapshot['total_events']}\n\n"
        "Providers:\n"
        + "\n".join(provider_lines)
        + "\n\nError counts (last 1h):\n"
        + "\n".join(error_count_lines)
        + "\n\nLast 10 error events:\n"
        + "\n".join(recent_error_lines)
    )

    if len(message) > 3900:
        message = message[:3900] + "\n... (truncated)"

    await context.bot.send_message(chat_id=chat_id, text=message)


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    # 1. Safety Check: Ignore updates that aren't new text messages
    # (e.g., edited messages, photos, or file uploads which have no .text)
    if not update.message or not update.message.text:
        return

    if update.update_id in seen_update_ids:
        log_event(
            "duplicate_update_ignored",
            {"update_id": update.update_id},
            session_id=str(update.effective_chat.id)
            if update.effective_chat
            else "unknown",
            turn_id=new_turn_id(),
            source="telegram",
            level="WARNING",
        )
        return

    seen_update_ids.add(update.update_id)
    seen_update_queue.append(update.update_id)
    while len(seen_update_queue) > 2000:
        oldest = seen_update_queue.popleft()
        if oldest in seen_update_ids:
            seen_update_ids.remove(oldest)

    chat_id = update.effective_chat.id
    text = update.message.text
    turn_id = new_turn_id()

    print(f"📩 Received: {text}")  # Debug log
    log_event(
        "incoming_message",
        {"text": text},
        session_id=str(chat_id),
        turn_id=turn_id,
        source="telegram",
    )

    # Init memory if new
    if chat_id not in user_memory:
        user_memory[chat_id] = []

    # 2. Add User message to history
    user_memory[chat_id].append({"role": "user", "content": text})

    # Show typing status so you know it's thinking
    await context.bot.send_chat_action(chat_id=chat_id, action="typing")

    try:
        # Pass only the last 6 messages
        recent_history = user_memory[chat_id][-6:]

        # CALL THE BRAIN
        response_text = process_user_message(
            recent_history,
            session_id=str(chat_id),
            turn_id=turn_id,
        )

        # 3. Safety Check: Ensure we actually got a text string back
        if not response_text:
            response_text = "⚠️ The AI returned an empty response. Please try again."

        # 4. Add AI response to history
        user_memory[chat_id].append({"role": "assistant", "content": response_text})
        log_event(
            "outgoing_message",
            {"text": response_text},
            session_id=str(chat_id),
            turn_id=turn_id,
            source="telegram",
        )

        await context.bot.send_message(chat_id=chat_id, text=response_text)

    except Exception as e:
        import traceback

        traceback.print_exc()  # Print full error to your terminal for easier debugging
        log_event(
            "handler_exception",
            {"error": str(e)},
            session_id=str(chat_id),
            turn_id=turn_id,
            source="telegram",
            level="ERROR",
        )
        await context.bot.send_message(
            chat_id=chat_id, text=f"⚠️ Critical Error: {str(e)}"
        )


if __name__ == "__main__":
    TOKEN = os.getenv("TELEGRAM_TOKEN")
    app = ApplicationBuilder().token(TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("health", health))
    app.add_handler(MessageHandler(filters.TEXT & (~filters.COMMAND), handle_message))

    print("Bot is polling...")
    app.run_polling()
