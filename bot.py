import asyncio
import logging
import os
import sqlite3
import tempfile
from aiohttp import web
import edge_tts
from aiogram import Bot, Dispatcher, F, Router
from aiogram.filters import CommandStart
from aiogram.types import (
    CallbackQuery,
    FSInputFile,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

logging.basicConfig(level=logging.INFO)

BOT_TOKEN = os.getenv("BOT_TOKEN")
PORT = int(os.getenv("PORT", 8080))
DB_PATH = os.getenv("DB_PATH", "tts_users.db")
MAX_CHUNK_LEN = 3800

VOICES: dict[str, tuple[str, str]] = {
    "dmitry": ("ru-RU-DmitryNeural", "🇷🇺 Дмитрий"),
    "svetlana": ("ru-RU-SvetlanaNeural", "🇷🇺 Светлана"),
    "guy": ("en-US-GuyNeural", "🇺🇸 Guy"),
    "jenny": ("en-US-JennyNeural", "🇺🇸 Jenny"),
    "ryan": ("en-GB-RyanNeural", "🇬🇧 Ryan"),
    "sonia": ("en-GB-SoniaNeural", "🇬🇧 Sonia"),
    "conrad": ("de-DE-ConradNeural", "🇩🇪 Conrad"),
    "katja": ("de-DE-KatjaNeural", "🇩🇪 Katja"),
    "kilian": ("de-DE-KilianNeural", "🇩🇪 Kilian"),
    "henri": ("fr-FR-HenriNeural", "🇫🇷 Henri"),
    "denise": ("fr-FR-DeniseNeural", "🇫🇷 Denise"),
    "alvaro": ("es-ES-AlvaroNeural", "🇪🇸 Álvaro"),
    "elvira": ("es-ES-ElviraNeural", "🇪🇸 Elvira"),
}

VOICES_PER_PAGE = 6
VOICE_KEYS = list(VOICES.keys())
TOTAL_PAGES = max(1, (len(VOICE_KEYS) + VOICES_PER_PAGE - 1) // VOICES_PER_PAGE)

OUTPUT_MODES = {
    "both": "📦 Голосовое + MP3",
    "voice": "🎤 Только голосовое",
    "mp3": "🎵 Только MP3",
}
OUTPUT_MODE_ORDER = ["both", "voice", "mp3"]

RATE_STEPS = [-30, -15, 0, 15, 30]
PITCH_STEPS = [-20, -10, 0, 10, 20]

DEFAULT_SETTINGS = {
    "voice": "dmitry",
    "rate": 0,          # в %: -30..+30
    "pitch": 0,         # в Hz: -20..+20
    "output_mode": "both",
}

user_pages: dict[int, int] = {}

router = Router()


def split_text_into_chunks(text: str, max_len: int = MAX_CHUNK_LEN) -> list[str]:
    """Делит текст на части не длиннее max_len по абзацам, предложениям или пробелам."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_len:
        return [text]

    chunks: list[str] = []
    remaining = text

    while len(remaining) > max_len:
        window = remaining[:max_len]
        split_pos = -1

        for sep in ("\n\n", "\n"):
            pos = window.rfind(sep)
            if pos >= max_len // 2:
                split_pos = pos + len(sep)
                break

        if split_pos == -1:
            for sep in (". ", "! ", "? ", ".\n", "!\n", "?\n"):
                pos = window.rfind(sep)
                if pos >= max_len // 2:
                    split_pos = pos + len(sep)
                    break

        if split_pos == -1:
            pos = window.rfind(" ")
            if pos > 0:
                split_pos = pos + 1

        if split_pos <= 0:
            split_pos = max_len

        chunk = remaining[:split_pos].strip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[split_pos:].strip()

    if remaining:
        chunks.append(remaining)

    return chunks


def get_page_for_voice(voice_key: str) -> int:
    if voice_key in VOICE_KEYS:
        return VOICE_KEYS.index(voice_key) // VOICES_PER_PAGE
    return 0


def get_user_page(user_id: int, current_voice: str) -> int:
    page = user_pages.get(user_id)
    if page is None or not (0 <= page < TOTAL_PAGES):
        page = get_page_for_voice(current_voice)
        user_pages[user_id] = page
    return page


# --- Работа с SQLite ---
def init_db(db_path: str = DB_PATH) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user_settings (
                user_id INTEGER PRIMARY KEY,
                voice TEXT NOT NULL DEFAULT 'dmitry',
                rate INTEGER NOT NULL DEFAULT 0,
                pitch INTEGER NOT NULL DEFAULT 0,
                output_mode TEXT NOT NULL DEFAULT 'both'
            )
            """
        )
        columns = {
            row[1] for row in conn.execute("PRAGMA table_info(user_settings)").fetchall()
        }
        if "output_mode" not in columns:
            conn.execute(
                "ALTER TABLE user_settings ADD COLUMN output_mode TEXT NOT NULL DEFAULT 'both'"
            )
        conn.commit()


def get_user_settings(user_id: int, db_path: str = DB_PATH) -> dict:
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT voice, rate, pitch, output_mode FROM user_settings WHERE user_id = ?",
            (user_id,),
        ).fetchone()

        if row is not None:
            voice, rate, pitch, output_mode = row
            if (
                voice in VOICES
                and rate in RATE_STEPS
                and pitch in PITCH_STEPS
                and output_mode in OUTPUT_MODES
            ):
                return {
                    "voice": voice,
                    "rate": rate,
                    "pitch": pitch,
                    "output_mode": output_mode,
                }

        save_user_settings(user_id, DEFAULT_SETTINGS, db_path=db_path)
        return DEFAULT_SETTINGS.copy()


def save_user_settings(user_id: int, settings: dict, db_path: str = DB_PATH) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO user_settings (user_id, voice, rate, pitch, output_mode)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                voice = excluded.voice,
                rate = excluded.rate,
                pitch = excluded.pitch,
                output_mode = excluded.output_mode
            """,
            (
                user_id,
                settings["voice"],
                settings["rate"],
                settings["pitch"],
                settings["output_mode"],
            ),
        )
        conn.commit()


def format_rate(rate: int) -> str:
    return f"{rate:+d}%"


def format_pitch(pitch: int) -> str:
    return f"{pitch:+d}Hz"


def get_controls_keyboard(settings: dict, page: int) -> InlineKeyboardMarkup:
    cur_voice = settings["voice"]
    cur_rate = settings["rate"]
    cur_pitch = settings["pitch"]
    cur_mode = settings["output_mode"]

    page = max(0, min(TOTAL_PAGES - 1, page))
    start_idx = page * VOICES_PER_PAGE
    end_idx = start_idx + VOICES_PER_PAGE
    page_keys = VOICE_KEYS[start_idx:end_idx]

    rows: list[list[InlineKeyboardButton]] = []

    voice_row: list[InlineKeyboardButton] = []
    for key in page_keys:
        _, label = VOICES[key]
        mark = "✅ " if key == cur_voice else ""
        voice_row.append(
            InlineKeyboardButton(text=f"{mark}{label}", callback_data=f"set:voice:{key}")
        )
        if len(voice_row) == 2:
            rows.append(voice_row)
            voice_row = []
    if voice_row:
        rows.append(voice_row)

    prev_page = (page - 1) % TOTAL_PAGES
    next_page = (page + 1) % TOTAL_PAGES
    rows.append([
        InlineKeyboardButton(text="◀️", callback_data=f"page:{prev_page}"),
        InlineKeyboardButton(
            text=f"Стр. {page + 1}/{TOTAL_PAGES}",
            callback_data="noop",
        ),
        InlineKeyboardButton(text="▶️", callback_data=f"page:{next_page}"),
    ])

    rows.append([
        InlineKeyboardButton(text="🐢 Скорость -", callback_data="step:rate:-1"),
        InlineKeyboardButton(text=f"⚡ {format_rate(cur_rate)}", callback_data="noop"),
        InlineKeyboardButton(text="🐇 Скорость +", callback_data="step:rate:1"),
    ])

    rows.append([
        InlineKeyboardButton(text="🔽 Тон -", callback_data="step:pitch:-1"),
        InlineKeyboardButton(text=f"🎼 {format_pitch(cur_pitch)}", callback_data="noop"),
        InlineKeyboardButton(text="🔼 Тон +", callback_data="step:pitch:1"),
    ])

    rows.append([
        InlineKeyboardButton(
            text=f"Формат: {OUTPUT_MODES[cur_mode]}",
            callback_data="cycle_mode",
        ),
    ])

    rows.append([
        InlineKeyboardButton(text="🔄 Сбросить настройки", callback_data="reset_settings"),
    ])

    return InlineKeyboardMarkup(inline_keyboard=rows)


def build_status_text(settings: dict) -> str:
    voice_label = VOICES[settings["voice"]][1]
    mode_label = OUTPUT_MODES[settings["output_mode"]]
    return (
        "Отправь текст любой длины — длинные тексты разобью на части автоматически.\n\n"
        f"Голос: **{voice_label}**\n"
        f"Скорость: **{format_rate(settings['rate'])}** | "
        f"Тон: **{format_pitch(settings['pitch'])}**\n"
        f"Формат: **{mode_label}**"
    )


@router.message(CommandStart())
async def cmd_start(message: Message):
    user_id = message.from_user.id
    settings = get_user_settings(user_id)
    page = get_user_page(user_id, settings["voice"])
    await message.answer(
        build_status_text(settings),
        reply_markup=get_controls_keyboard(settings, page),
        parse_mode="Markdown",
    )


@router.callback_query(F.data == "noop")
async def on_noop(callback: CallbackQuery):
    await callback.answer()


@router.callback_query(F.data.startswith("page:"))
async def on_page(callback: CallbackQuery):
    try:
        new_page = int(callback.data.split(":", 1)[1])
    except ValueError:
        await callback.answer()
        return

    new_page = max(0, min(TOTAL_PAGES - 1, new_page))
    user_id = callback.from_user.id
    user_pages[user_id] = new_page
    settings = get_user_settings(user_id)

    await callback.message.edit_reply_markup(
        reply_markup=get_controls_keyboard(settings, new_page)
    )
    await callback.answer(f"Страница {new_page + 1} из {TOTAL_PAGES}")


@router.callback_query(F.data.startswith("set:voice:"))
async def on_set_voice(callback: CallbackQuery):
    voice_key = callback.data.split(":", 2)[2]
    if voice_key not in VOICES:
        await callback.answer("Неизвестный голос")
        return

    user_id = callback.from_user.id
    settings = get_user_settings(user_id)
    settings["voice"] = voice_key
    save_user_settings(user_id, settings)
    page = get_user_page(user_id, voice_key)

    await callback.message.edit_text(
        build_status_text(settings),
        reply_markup=get_controls_keyboard(settings, page),
        parse_mode="Markdown",
    )
    await callback.answer(f"Голос: {VOICES[voice_key][1]}")


@router.callback_query(F.data.startswith("step:"))
async def on_step_param(callback: CallbackQuery):
    _, param, direction_str = callback.data.split(":")
    delta = int(direction_str)
    user_id = callback.from_user.id
    settings = get_user_settings(user_id)
    page = get_user_page(user_id, settings["voice"])

    if param == "rate":
        idx = RATE_STEPS.index(settings["rate"]) if settings["rate"] in RATE_STEPS else 2
        new_idx = max(0, min(len(RATE_STEPS) - 1, idx + delta))
        settings["rate"] = RATE_STEPS[new_idx]
        save_user_settings(user_id, settings)
        await callback.answer(f"Скорость: {format_rate(settings['rate'])}")
    elif param == "pitch":
        idx = PITCH_STEPS.index(settings["pitch"]) if settings["pitch"] in PITCH_STEPS else 2
        new_idx = max(0, min(len(PITCH_STEPS) - 1, idx + delta))
        settings["pitch"] = PITCH_STEPS[new_idx]
        save_user_settings(user_id, settings)
        await callback.answer(f"Тон: {format_pitch(settings['pitch'])}")
    else:
        await callback.answer()
        return

    await callback.message.edit_text(
        build_status_text(settings),
        reply_markup=get_controls_keyboard(settings, page),
        parse_mode="Markdown",
    )


@router.callback_query(F.data == "cycle_mode")
async def on_cycle_mode(callback: CallbackQuery):
    user_id = callback.from_user.id
    settings = get_user_settings(user_id)
    page = get_user_page(user_id, settings["voice"])

    cur_mode = settings["output_mode"]
    idx = OUTPUT_MODE_ORDER.index(cur_mode) if cur_mode in OUTPUT_MODE_ORDER else 0
    next_mode = OUTPUT_MODE_ORDER[(idx + 1) % len(OUTPUT_MODE_ORDER)]

    settings["output_mode"] = next_mode
    save_user_settings(user_id, settings)

    await callback.message.edit_text(
        build_status_text(settings),
        reply_markup=get_controls_keyboard(settings, page),
        parse_mode="Markdown",
    )
    await callback.answer(OUTPUT_MODES[next_mode])


@router.callback_query(F.data == "reset_settings")
async def on_reset_settings(callback: CallbackQuery):
    user_id = callback.from_user.id
    settings = DEFAULT_SETTINGS.copy()
    save_user_settings(user_id, settings)
    page = get_page_for_voice(settings["voice"])
    user_pages[user_id] = page

    await callback.message.edit_text(
        build_status_text(settings),
        reply_markup=get_controls_keyboard(settings, page),
        parse_mode="Markdown",
    )
    await callback.answer("Настройки сброшены")


async def synthesize_chunk_to_temp(
    chunk: str,
    voice_id: str,
    rate_str: str,
    pitch_str: str,
) -> str:
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
            temp_path = tmp.name

        communicate = edge_tts.Communicate(
            text=chunk,
            voice=voice_id,
            rate=rate_str,
            pitch=pitch_str,
        )
        await communicate.save(temp_path)
        return temp_path
    except Exception:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        raise


@router.message(F.text)
async def handle_text(message: Message):
    chunks = split_text_into_chunks(message.text, MAX_CHUNK_LEN)
    if not chunks:
        return

    user_id = message.from_user.id
    settings = get_user_settings(user_id)
    page = get_user_page(user_id, settings["voice"])

    voice_id, voice_label = VOICES[settings["voice"]]
    rate_str = format_rate(settings["rate"])
    pitch_str = format_pitch(settings["pitch"])
    mode = settings["output_mode"]

    send_voice = mode in ("both", "voice")
    send_mp3 = mode in ("both", "mp3")
    total = len(chunks)
    kb = get_controls_keyboard(settings, page)

    status_text = (
        "🎙 Генерирую озвучку..."
        if total == 1
        else f"🎙 Текст разбит на {total} частей. Генерирую часть 1/{total}..."
    )
    status_msg = await message.answer(status_text)

    try:
        for idx, chunk in enumerate(chunks, start=1):
            if total > 1:
                try:
                    await status_msg.edit_text(
                        f"🎙 Озвучиваю часть {idx} из {total}..."
                    )
                except Exception:
                    pass

            temp_path = await synthesize_chunk_to_temp(
                chunk=chunk,
                voice_id=voice_id,
                rate_str=rate_str,
                pitch_str=pitch_str,
            )

            try:
                slug = "_".join(chunk.split()[:3])
                safe_slug = (
                    "".join(ch for ch in slug if ch.isalnum() or ch == "_")[:20] or "tts"
                )
                prefix = f"part{idx}_" if total > 1 else ""
                mp3_filename = f"{prefix}{safe_slug}.mp3"

                part_tag = f" (часть {idx}/{total})" if total > 1 else ""
                is_last_chunk = idx == total

                if send_voice:
                    await message.answer_voice(
                        voice=FSInputFile(temp_path, filename=f"{prefix}voice.mp3"),
                        caption=f"Часть {idx}/{total}" if total > 1 else None,
                        reply_markup=(
                            kb if (is_last_chunk and not send_mp3) else None
                        ),
                    )

                if send_mp3:
                    await message.answer_audio(
                        audio=FSInputFile(temp_path, filename=mp3_filename),
                        title=f"{chunk[:35]}{part_tag}",
                        performer=voice_label,
                        reply_markup=kb if is_last_chunk else None,
                    )
            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)

        await status_msg.delete()

    except Exception as e:
        logging.exception("Ошибка при генерации TTS")
        await status_msg.edit_text(f"Ошибка при озвучке: {e}")


# --- Веб-сервер для Render ---
async def health_check(request):
    return web.Response(text="Bot is alive!")


async def start_web_server():
    app = web.Application()
    app.router.add_get("/", health_check)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", PORT)
    await site.start()
    logging.info(f"Dummy web server started on port {PORT}")


async def main():
    if not BOT_TOKEN:
        raise ValueError("Не задана переменная окружения BOT_TOKEN!")

    init_db(DB_PATH)
    await start_web_server()

    bot = Bot(token=BOT_TOKEN)
    dp = Dispatcher()
    dp.include_router(router)

    await bot.delete_webhook(drop_pending_updates=True)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
