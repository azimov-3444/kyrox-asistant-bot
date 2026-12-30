# Telegram AI Asistent Bot

Shaxsiy AI asistent Telegram boti (`python-telegram-bot` + OpenAI-compatible API).

## Ishga tushirish

1. `.env` faylida `TELEGRAM_BOT_TOKEN` (va kerak bo'lsa `AI_BASE_URL` hamda `AI_MODEL`) ni kiriting.
2. Virtual muhit orqali botni ishga tushiring:

```powershell
.\.venv\Scripts\python.exe bot.py
```

## Buyruqlar

- `/start` — Botni boshlash
- `/clear` — Suhbat tarixini tozalash
- `/model` — Hozirgi model va API manzilini ko'rish
- `/system <matn>` — Asistent rolining ko'rsatmasini o'zgartirish
- `/help` — Yordam
