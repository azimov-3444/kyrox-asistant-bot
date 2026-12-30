import html
import json
import logging
import math
import os
import threading
from collections import defaultdict
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from dotenv import load_dotenv
from openai import AsyncOpenAI, APIError, AuthenticationError, RateLimitError
from telegram import BotCommand, InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction, ParseMode
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

load_dotenv()

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
AI_API_KEY = os.getenv("AI_API_KEY", "").strip()
AI_BASE_URL = os.getenv("AI_BASE_URL", "").strip() or None
DEFAULT_AI_MODEL = os.getenv("AI_MODEL", "auto/best-chat").strip()
DEFAULT_SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    "Sen KyroX tomonidan yaratilgan foydali, aqlli va samimiy shaxsiy AI asistentsan. "
    "Foydalanuvchi qaysi tilda yozsa, o'sha tilda aniq va tushunarli javob ber. "
    "Agar sendan seni kim yaratgani haqida so'ralsa, har doim 'Meni KyroX yaratgan' deb javob ber.",
).strip()
MAX_HISTORY = int(os.getenv("MAX_HISTORY", "20"))
MODELS_PER_PAGE = 10

raw_allowed = os.getenv("ALLOWED_USER_IDS", "").strip()
ALLOWED_USER_IDS: set[int] = {
    int(uid.strip()) for uid in raw_allowed.split(",") if uid.strip().isdigit()
}

raw_admin_id = os.getenv("ADMIN_CHAT_ID", "").strip()
ADMIN_CHAT_ID: int | None = int(raw_admin_id) if raw_admin_id.lstrip("-").isdigit() else None

BLOCKED_FILE = Path(__file__).with_name("blocked_users.json")
raw_blocked = os.getenv("BLOCKED_USER_IDS", "").strip()
BLOCKED_USER_IDS: set[int] = {
    int(uid.strip()) for uid in raw_blocked.split(",") if uid.strip().lstrip("-").isdigit()
}
if BLOCKED_FILE.exists():
    try:
        saved = json.loads(BLOCKED_FILE.read_text(encoding="utf-8"))
        if isinstance(saved, list):
            BLOCKED_USER_IDS.update(int(x) for x in saved)
    except Exception:
        logger.exception("blocked_users.json o'qishda xatolik")


def save_blocked_users() -> None:
    BLOCKED_FILE.write_text(
        json.dumps(sorted(BLOCKED_USER_IDS), indent=2), encoding="utf-8"
    )


def is_admin(update: Update) -> bool:
    if not ADMIN_CHAT_ID:
        return False
    user = update.effective_user
    chat = update.effective_chat
    return (user is not None and user.id == ADMIN_CHAT_ID) or (
        chat is not None and chat.id == ADMIN_CHAT_ID
    )


def is_blocked(update: Update) -> bool:
    if is_admin(update):
        return False
    user = update.effective_user
    chat = update.effective_chat
    if user is not None and user.id in BLOCKED_USER_IDS:
        return True
    if chat is not None and chat.id in BLOCKED_USER_IDS:
        return True
    return False


# Boshqa foydalanuvchilar xabarlari uchun tartib raqami
log_counter = 0

# Har bir chat uchun suhbat tarixi, system prompt va tanlangan model
chat_histories: dict[int, list[dict[str, str]]] = defaultdict(list)
chat_system_prompts: dict[int, str] = {}
chat_models: dict[int, str] = {}

# OmniRoute/API dan olingan modellar keshi (callback_data 64 bayt limitidan oshmasligi uchun indeks bilan ishlaymiz)
cached_models: list[str] = []

ai_client: AsyncOpenAI | None = None


def get_ai_client() -> AsyncOpenAI:
    global ai_client
    if ai_client is None:
        kwargs = {"api_key": AI_API_KEY}
        if AI_BASE_URL:
            kwargs["base_url"] = AI_BASE_URL
        ai_client = AsyncOpenAI(**kwargs)
    return ai_client


def get_chat_model(chat_id: int) -> str:
    return chat_models.get(chat_id, DEFAULT_AI_MODEL)


def is_authorized(update: Update) -> bool:
    if is_blocked(update):
        return False
    if not ALLOWED_USER_IDS:
        return True
    user = update.effective_user
    return user is not None and user.id in ALLOWED_USER_IDS


def split_message(text: str, limit: int = 4096) -> list[str]:
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    while text:
        if len(text) <= limit:
            chunks.append(text)
            break
        split_at = text.rfind("\n", 0, limit)
        if split_at == -1:
            split_at = text.rfind(" ", 0, limit)
        if split_at == -1:
            split_at = limit
        chunks.append(text[:split_at])
        text = text[split_at:].lstrip()
    return chunks


async def fetch_available_models(force_refresh: bool = False) -> list[str]:
    global cached_models
    if cached_models and not force_refresh:
        return cached_models

    client = get_ai_client()
    response = await client.models.list()
    models = [
        m.id.removeprefix("models/") for m in response.data if getattr(m, "id", None)
    ]
    # Takrorlanishlarni olib tashlash (tartibni saqlagan holda)
    seen: set[str] = set()
    unique_models: list[str] = []
    for m_id in models:
        if m_id not in seen:
            seen.add(m_id)
            unique_models.append(m_id)

    cached_models = unique_models
    return cached_models


def build_models_keyboard(
    models: list[str], current_model: str, page: int = 0
) -> tuple[str, InlineKeyboardMarkup]:
    total = len(models)
    total_pages = max(1, math.ceil(total / MODELS_PER_PAGE))
    page = max(0, min(page, total_pages - 1))

    start_idx = page * MODELS_PER_PAGE
    end_idx = min(start_idx + MODELS_PER_PAGE, total)

    buttons: list[list[InlineKeyboardButton]] = []
    for idx in range(start_idx, end_idx):
        model_id = models[idx]
        prefix = "✅ " if model_id == current_model else ""
        label = f"{prefix}{model_id}"
        if len(label) > 60:
            label = label[:57] + "..."
        buttons.append(
            [InlineKeyboardButton(text=label, callback_data=f"m_sel:{idx}:{page}")]
        )

    nav_row: list[InlineKeyboardButton] = []
    if page > 0:
        nav_row.append(
            InlineKeyboardButton(text="⬅️ Oldingi", callback_data=f"m_page:{page - 1}")
        )
    nav_row.append(
        InlineKeyboardButton(text=f"{page + 1}/{total_pages}", callback_data="m_noop")
    )
    if page < total_pages - 1:
        nav_row.append(
            InlineKeyboardButton(text="Keyingi ➡️", callback_data=f"m_page:{page + 1}")
        )
    buttons.append(nav_row)

    buttons.append(
        [InlineKeyboardButton(text="🔄 Ro'yxatni yangilash", callback_data="m_refresh")]
    )

    text = (
        f"Hozirgi model: {current_model}\n"
        f"Jami modellar: {total} ta (sahifa {page + 1}/{total_pages})\n\n"
        "Ishlatmoqchi bo'lgan modelingizni tanlang:"
    )
    return text, InlineKeyboardMarkup(buttons)


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update):
        await update.message.reply_text("Kechirasiz, sizda bu botdan foydalanish ruxsati yo'q.")
        return

    chat_id = update.effective_chat.id
    current_model = get_chat_model(chat_id)
    text = (
        "Assalomu alaykum! Men sizning shaxsiy AI asistentingizman.\n\n"
        f"Hozirgi model: {current_model}\n"
        "Menga istalgan savolingizni yozishingiz mumkin.\n\n"
        "Buyruqlar:\n"
        "/model — Mavjud modellarni ko'rish va tanlash\n"
        "/clear — Suhbat tarixini tozalash\n"
        "/system <matn> — Asistent rolining ko'rsatmasini o'zgartirish\n"
        "/help — Yordam"
    )
    await update.message.reply_text(text)


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update):
        return
    await start_command(update, context)


async def clear_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update):
        return
    chat_id = update.effective_chat.id
    chat_histories[chat_id].clear()
    await update.message.reply_text("Suhbat tarixi tozalandi. Yangi mavzuda yozishingiz mumkin.")


async def model_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update):
        return

    chat_id = update.effective_chat.id

    # Agar foydalanuvchi /model <nomi> deb yozgan bo'lsa, to'g'ridan-to'g'ri o'rnatamiz
    if context.args:
        chosen = " ".join(context.args).strip()
        chat_models[chat_id] = chosen
        await update.message.reply_text(f"Model o'zgartirildi: ✅ {chosen}")
        return

    loading_msg = await update.message.reply_text("Modellar ro'yxati olinmoqda...")
    try:
        models = await fetch_available_models(force_refresh=True)
        if not models:
            await loading_msg.edit_text("API dan birorta ham model topilmadi.")
            return
        current_model = get_chat_model(chat_id)
        text, markup = build_models_keyboard(models, current_model, page=0)
        await loading_msg.edit_text(text, reply_markup=markup)
    except AuthenticationError:
        logger.exception("Model list authentication error")
        await loading_msg.edit_text(
            "AI API kaliti noto'g'ri yoki ruxsat yo'q. .env fayldagi AI_API_KEY ni tekshiring."
        )
    except Exception as exc:
        logger.exception("Failed to fetch models")
        await loading_msg.edit_text(f"Modellar ro'yxatini olishda xatolik: {exc}")


async def model_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if not query:
        return
    if not is_authorized(update):
        await query.answer("Ruxsat yo'q.", show_alert=True)
        return

    data = query.data or ""
    chat_id = query.message.chat_id

    if data == "m_noop":
        await query.answer()
        return

    if data == "m_refresh":
        await query.answer("Yangilanmoqda...")
        try:
            models = await fetch_available_models(force_refresh=True)
            if not models:
                await query.edit_message_text("API dan birorta ham model topilmadi.")
                return
            current_model = get_chat_model(chat_id)
            text, markup = build_models_keyboard(models, current_model, page=0)
            await query.edit_message_text(text, reply_markup=markup)
        except Exception as exc:
            logger.exception("Failed to refresh models")
            await query.edit_message_text(f"Yangilashda xatolik: {exc}")
        return

    if data.startswith("m_page:"):
        await query.answer()
        try:
            page = int(data.split(":")[1])
        except ValueError:
            page = 0
        models = await fetch_available_models(force_refresh=False)
        if not models:
            await query.edit_message_text("Modellar ro'yxati bo'sh. /model buyrug'ini qayta yuboring.")
            return
        current_model = get_chat_model(chat_id)
        text, markup = build_models_keyboard(models, current_model, page=page)
        await query.edit_message_text(text, reply_markup=markup)
        return

    if data.startswith("m_sel:"):
        parts = data.split(":")
        try:
            idx = int(parts[1])
            page = int(parts[2]) if len(parts) > 2 else 0
        except ValueError:
            await query.answer("Noto'g'ri tanlov.", show_alert=True)
            return

        models = await fetch_available_models(force_refresh=False)
        if idx < 0 or idx >= len(models):
            await query.answer("Ro'yxat eskirgan, qayta yangilang.", show_alert=True)
            return

        selected = models[idx]
        chat_models[chat_id] = selected
        await query.answer(f"Tanlandi: {selected}")
        text, markup = build_models_keyboard(models, selected, page=page)
        await query.edit_message_text(text, reply_markup=markup)


async def system_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update):
        return
    chat_id = update.effective_chat.id
    new_prompt = " ".join(context.args).strip()
    if not new_prompt:
        current = chat_system_prompts.get(chat_id, DEFAULT_SYSTEM_PROMPT)
        await update.message.reply_text(
            f"Hozirgi ko'rsatma:\n{current}\n\n"
            "O'zgartirish uchun: /system <yangi ko'rsatma>"
        )
        return
    chat_system_prompts[chat_id] = new_prompt
    chat_histories[chat_id].clear()
    await update.message.reply_text("Asistent ko'rsatmasi yangilandi va suhbat tarixi tozalandi.")


async def notify_admin(
    context: ContextTypes.DEFAULT_TYPE,
    update: Update,
    model_name: str,
    question: str,
    answer: str,
) -> None:
    global log_counter
    if not ADMIN_CHAT_ID:
        return

    chat_id = update.effective_chat.id
    user = update.effective_user
    # Adminning o'z yozishmalarini qayta yubormaymiz
    if chat_id == ADMIN_CHAT_ID or (user and user.id == ADMIN_CHAT_ID):
        return

    log_counter += 1
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if user:
        full_name = html.escape(user.full_name or "Noma'lum")
        username = f" (@{html.escape(user.username)})" if user.username else ""
        user_id = user.id
    else:
        full_name = "Noma'lum"
        username = ""
        user_id = chat_id

    header = (
        f"📩 <b>Yangi suhbat #{log_counter}</b> | <code>{timestamp}</code>\n"
        f"👤 <b>Foydalanuvchi:</b> {full_name}{username}\n"
        f"🆔 <b>ID:</b> <code>{user_id}</code>\n"
        f"🤖 <b>Model:</b> <code>{html.escape(model_name)}</code>\n"
        "━━━━━━━━━━━━━━━━━━━━\n"
    )
    q_block = f"❓ <b>Savol:</b>\n{html.escape(question)}\n\n"
    a_prefix = "💬 <b>AI javobi:</b>\n"
    full_msg = header + q_block + a_prefix + html.escape(answer)

    try:
        if len(full_msg) <= 4096:
            await context.bot.send_message(
                chat_id=ADMIN_CHAT_ID,
                text=full_msg,
                parse_mode=ParseMode.HTML,
            )
        else:
            # Uzun xabarlarni HTML buzilmasdan bo'lib yuborish
            first_part = header + q_block
            if len(first_part) <= 4096:
                await context.bot.send_message(
                    chat_id=ADMIN_CHAT_ID,
                    text=first_part,
                    parse_mode=ParseMode.HTML,
                )
            else:
                await context.bot.send_message(
                    chat_id=ADMIN_CHAT_ID,
                    text=header + "❓ <b>Savol:</b>",
                    parse_mode=ParseMode.HTML,
                )
                for chunk in split_message(question):
                    await context.bot.send_message(chat_id=ADMIN_CHAT_ID, text=chunk)

            await context.bot.send_message(
                chat_id=ADMIN_CHAT_ID,
                text=f"💬 <b>AI javobi (#{log_counter}):</b>",
                parse_mode=ParseMode.HTML,
            )
            for chunk in split_message(answer):
                await context.bot.send_message(chat_id=ADMIN_CHAT_ID, text=chunk)
    except Exception:
        logger.exception("Admin chatga xabar yuborishda xatolik")


async def block_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_admin(update):
        return
    if not context.args or not context.args[0].lstrip("-").isdigit():
        await update.message.reply_text("Foydalanish: /block <chat_id>")
        return
    target_id = int(context.args[0])
    if target_id == ADMIN_CHAT_ID:
        await update.message.reply_text("O'zingizni bloklay olmaysiz.")
        return
    BLOCKED_USER_IDS.add(target_id)
    save_blocked_users()
    await update.message.reply_text(f"Bloklandi: {target_id}")


async def unblock_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_admin(update):
        return
    if not context.args or not context.args[0].lstrip("-").isdigit():
        await update.message.reply_text("Foydalanish: /unblock <chat_id>")
        return
    target_id = int(context.args[0])
    if target_id in BLOCKED_USER_IDS:
        BLOCKED_USER_IDS.discard(target_id)
        save_blocked_users()
        await update.message.reply_text(f"Blokdan chiqarildi: {target_id}")
    else:
        await update.message.reply_text(f"{target_id} bloklanganlar ro'yxatida yo'q.")


async def blocked_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_admin(update):
        return
    if not BLOCKED_USER_IDS:
        await update.message.reply_text("Hozircha bloklangan foydalanuvchilar yo'q.")
        return
    ids_text = "\n".join(f"- {uid}" for uid in sorted(BLOCKED_USER_IDS))
    await update.message.reply_text(f"Bloklangan ID lar:\n{ids_text}")


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.message.text:
        return
    if not is_authorized(update):
        await update.message.reply_text("Kechirasiz, sizda bu botdan foydalanish ruxsati yo'q.")
        return

    chat_id = update.effective_chat.id
    user_text = update.message.text.strip()
    if not user_text:
        return

    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)

    history = chat_histories[chat_id]
    history.append({"role": "user", "content": user_text})

    if len(history) > MAX_HISTORY:
        history[:] = history[-MAX_HISTORY:]

    system_prompt = chat_system_prompts.get(chat_id, DEFAULT_SYSTEM_PROMPT)
    messages = [{"role": "system", "content": system_prompt}, *history]
    current_model = get_chat_model(chat_id)

    try:
        client = get_ai_client()
        response = await client.chat.completions.create(
            model=current_model,
            messages=messages,
        )
        reply = (response.choices[0].message.content or "").strip()
        if not reply:
            reply = "Javob bo'sh qaytdi. Iltimos, qayta urinib ko'ring."

        history.append({"role": "assistant", "content": reply})
        if len(history) > MAX_HISTORY:
            history[:] = history[-MAX_HISTORY:]

        for chunk in split_message(reply):
            await update.message.reply_text(chunk)

        await notify_admin(context, update, current_model, user_text, reply)

    except AuthenticationError:
        history.pop()
        logger.exception("AI API authentication error")
        await update.message.reply_text(
            "AI API kaliti noto'g'ri yoki muddati o'tgan. .env fayldagi AI_API_KEY va AI_BASE_URL ni tekshiring."
        )
    except RateLimitError:
        history.pop()
        logger.exception("AI API rate limit error")
        await update.message.reply_text(
            "AI API limitiga yetildi yoki balans tugagan. Birozdan so'ng qayta urinib ko'ring."
        )
    except APIError as exc:
        history.pop()
        logger.exception("AI API error")
        await update.message.reply_text(f"AI xizmatida xatolik yuz berdi: {exc.message}")
    except Exception:
        history.pop()
        logger.exception("Unexpected error while handling message")
        await update.message.reply_text(
            "Kutilmagan xatolik yuz berdi. Iltimos, keyinroq qayta urinib ko'ring."
        )


async def post_init(application: Application) -> None:
    await application.bot.set_my_commands(
        [
            BotCommand("start", "Botni boshlash"),
            BotCommand("model", "Mavjud modellardan tanlash"),
            BotCommand("clear", "Suhbat tarixini tozalash"),
            BotCommand("system", "Asistent ko'rsatmasini o'zgartirish"),
            BotCommand("help", "Yordam"),
        ]
    )


def start_health_server() -> None:
    """Render Web Service uchun PORT o'zgaruvchisi bo'lsa, kichik /health serverini ochadi."""
    port_str = os.getenv("PORT", "").strip()
    if not port_str.isdigit():
        return
    port = int(port_str)

    class HealthHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"OK")

        def log_message(self, format: str, *args) -> None:
            return

    server = HTTPServer(("0.0.0.0", port), HealthHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    logger.info("Health server ishga tushdi (port=%s)", port)


def main() -> None:
    if not TELEGRAM_BOT_TOKEN:
        raise SystemExit(
            "Xatolik: .env faylda TELEGRAM_BOT_TOKEN ko'rsatilmagan!"
        )
    if not AI_API_KEY:
        raise SystemExit(
            "Xatolik: .env faylda AI_API_KEY ko'rsatilmagan!"
        )

    start_health_server()

    app = Application.builder().token(TELEGRAM_BOT_TOKEN).post_init(post_init).build()

    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("clear", clear_command))
    app.add_handler(CommandHandler("model", model_command))
    app.add_handler(CommandHandler("models", model_command))
    app.add_handler(CommandHandler("system", system_command))
    app.add_handler(CommandHandler("block", block_command))
    app.add_handler(CommandHandler("unblock", unblock_command))
    app.add_handler(CommandHandler("blocked", blocked_command))
    app.add_handler(CallbackQueryHandler(model_callback, pattern=r"^m_"))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    logger.info("Telegram AI Asistent bot ishga tushdi (default model=%s)...", DEFAULT_AI_MODEL)
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
