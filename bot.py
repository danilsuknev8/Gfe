import asyncio
import gc
import io
import logging
import os
import shutil
import sqlite3
import subprocess
import tempfile
import urllib.request
from aiohttp import web
import soundfile as sf
import torch
from aiogram import Bot, Dispatcher, F, Router
from aiogram.filters import CommandStart
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

logging.basicConfig(level=logging.INFO)

BOT_TOKEN = os.getenv("BOT_TOKEN")
PORT = int(os.getenv("PORT", 8080))
DB_PATH = os.getenv("DB_PATH", "tts_users.db")
MODEL_PATH = "v4_ru.pt"
MODEL_URL = "https://models.silero.ai/models/tts/ru/v4_ru.pt"

SAMPLE_RATE = 48000
MAX_CHUNK_LEN = 800

SPEAKERS: dict[str, str] = {
    "aidar": "🎙 Айдар (М)",
    "baya": "🎙 Бая (Ж)",
    "kseniya": "🎙 Ксения (Ж)",
    "xenia": "🎙 Ксения-2 (Ж)",
    "eugene": "🎙 Евгений (М)",
}

SPEAKER_KEYS = list(SPEAKERS.keys())
SPEAKERS_PER_PAGE = 6
TOTAL_PAGES = max(1, (len(SPEAKER_KEYS) + SPEAKERS_PER_PAGE - 1) // SPEAKERS_PER_PAGE)

OUTPUT_MODES = {
    "both": "📦 Голосовое + Аудио",
    "voice": "🎤 Только голосовое",
    "audio": "🎵 Только файл",
}
OUTPUT_MODE_ORDER = ["both", "voice", "audio"]

DEFAULT_SETTINGS = {
    "speaker": "aidar",
    "output_mode": "both",
}

user_pages: dict[int, int] = {}
tts_model = None
model_loading_error = None
has_ffmpeg = shutil.which("ffmpeg") is not None

router = Router()


def split_text_into_chunks(text: str, max_len: int = MAX_CHUNK_LEN) -> list[str]:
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

        for sep in ("\n\n", "\n", ". ", "! ", "? ", ".\n", "!\n", "?\n", " "):
            pos = window.rfind(sep)
            if pos >= max_len // 2 or (sep == " " and pos > 0):
                split_pos = pos + len(sep)
                break

        if split_pos <= 0:
            split_pos = max_len

        chunk = remaining[:split_pos].strip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[split_pos:].strip()

    if remaining:
        chunks.append(remaining)

    return chunks


# --- SQLite ---
def init_db(db_path: str = DB_PATH) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS silero_user_settings (
                user_id INTEGER PRIMARY KEY,
                speaker TEXT NOT NULL DEFAULT 'aidar',
                output_mode TEXT NOT NULL DEFAULT 'both'
            )
            """
        )
        conn.commit()


def get_user_settings(user_id: int, db_path: str = DB_PATH) -> dict:
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT speaker, output_mode FROM silero_user_settings WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        if row is not None:
            speaker, output_mode = row
            if speaker in SPEAKERS and output_mode in OUTPUT_MODES:
                return {"speaker": speaker, "output_mode": output_mode}
        save_user_settings(user_id, DEFAULT_SETTINGS, db_path=db_path)
        return DEFAULT_SETTINGS.copy()


def save_user_settings(user_id: int, settings: dict, db_path: str = DB_PATH) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO silero_user_settings (user_id, speaker, output_mode)
            VALUES (?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                speaker = excluded.speaker,
                output_mode = excluded.output_mode
            """,
            (user_id, settings["speaker"], settings["output_mode"]),
        )
        conn.commit()


def get_user_page(user_id: int, speaker: str) -> int:
    page = user_pages.get(user_id)
    if page is None or not (0 <= page < TOTAL_PAGES):
        idx = SPEAKER_KEYS.index(speaker) if speaker in SPEAKER_KEYS else 0
        page = idx // SPEAKERS_PER_PAGE
        user_pages[user_id] = page
    return page


def get_controls_keyboard(settings: dict, page: int) -> InlineKeyboardMarkup:
    cur_speaker = settings["speaker"]
    cur_mode = settings["output_mode"]
    page = max(0, min(TOTAL_PAGES - 1, page))
    page_keys = SPEAKER_KEYS[page * SPEAKERS_PER_PAGE : (page + 1) * SPEAKERS_PER_PAGE]

    rows: list[list[InlineKeyboardButton]] = []
    row: list[InlineKeyboardButton] = []
    for key in page_keys:
        mark = "✅ " if key == cur_speaker else ""
        row.append(
            InlineKeyboardButton(text=f"{mark}{SPEAKERS[key]}", callback_data=f"spk:{key}")
        )
        if len(row) == 2:
            rows.append(row)
            row = []
    if row:
        rows.append(row)

    if TOTAL_PAGES > 1:
        rows.append([
            InlineKeyboardButton(text="◀️", callback_data=f"pg:{(page - 1) % TOTAL_PAGES}"),
            InlineKeyboardButton(text=f"Стр. {page + 1}/{TOTAL_PAGES}", callback_data="noop"),
            InlineKeyboardButton(text="▶️", callback_data=f"pg:{(page + 1) % TOTAL_PAGES}"),
        ])

    rows.append([
        InlineKeyboardButton(
            text=f"Формат: {OUTPUT_MODES[cur_mode]}",
            callback_data="cycle_mode",
        )
    ])
    rows.append([
        InlineKeyboardButton(text="🔄 Сбросить", callback_data="reset_settings")
    ])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def build_status_text(settings: dict) -> str:
    return (
        "Озвучка через **Silero TTS (v4_ru)**.\n"
        "Можно ставить ударение знаком `+` перед ударной гласной.\n\n"
        f"Голос: **{SPEAKERS[settings['speaker']]}**\n"
        f"Формат: **{OUTPUT_MODES[settings['output_mode']]}**"
    )


def _download_and_load_model():
    # Ограничиваем потоки CPU, чтобы не плодить лишние буферы в RAM
    torch.set_num_threads(2)
    if not os.path.exists(MODEL_PATH):
        logging.info("Скачиваю модель Silero v4_ru.pt...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

    logging.info("Загружаю модель в память...")
    importer = torch.package.PackageImporter(MODEL_PATH)
    model = importer.load_pickle("tts_models", "model")
    model.to(torch.device("cpu"))
    gc.collect()
    return model


async def load_model_background():
    global tts_model, model_loading_error
    try:
        tts_model = await asyncio.to_thread(_download_and_load_model)
        logging.info("Модель Silero успешно загружена и готова к работе!")
    except Exception as e:
        model_loading_error = str(e)
        logging.exception("Ошибка загрузки модели Silero")


def _synth_silero_audio(text: str, speaker: str) -> tuple[bytes, str]:
    with torch.no_grad():
        audio_tensor = tts_model.apply_tts(
            text=text,
            speaker=speaker,
            sample_rate=SAMPLE_RATE,
        )
        audio_np = audio_tensor.cpu().numpy()

    wav_buf = io.BytesIO()
    sf.write(wav_buf, audio_np, SAMPLE_RATE, format="WAV")
    wav_bytes = wav_buf.getvalue()
    del audio_tensor, audio_np
    gc.collect()

    if not has_ffmpeg:
        return wav_bytes, "wav"

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as in_f, \
         tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as out_f:
        in_path, out_path = in_f.name, out_f.name
        in_f.write(wav_bytes)

    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", in_path, "-codec:a", "libmp3lame", "-q:a", "4", out_path],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with open(out_path, "rb") as f:
            return f.read(), "mp3"
    except Exception:
        return wav_bytes, "wav"
    finally:
        for p in (in_path, out_path):
            if os.path.exists(p):
                os.remove(p)


@router.message(CommandStart())
async def cmd_start(message: Message):
    user_id = message.from_user.id
    settings = get_user_settings(user_id)
    page = get_user_page(user_id, settings["speaker"])
    await message.answer(
        build_status_text(settings),
        reply_markup=get_controls_keyboard(settings, page),
        parse_mode="Markdown",
    )


@router.callback_query(F.data == "noop")
async def on_noop(callback: CallbackQuery):
    await callback.answer()


@router.callback_query(F.data.startswith("pg:"))
async def on_page(callback: CallbackQuery):
    page = int(callback.data.split(":", 1)[1])
    user_id = callback.from_user.id
    user_pages[user_id] = page
    settings = get_user_settings(user_id)
    await callback.message.edit_reply_markup(
        reply_markup=get_controls_keyboard(settings, page)
    )
    await callback.answer()


@router.callback_query(F.data.startswith("spk:"))
async def on_speaker(callback: CallbackQuery):
    spk = callback.data.split(":", 1)[1]
    if spk not in SPEAKERS:
        await callback.answer("Неизвестный голос")
        return
    user_id = callback.from_user.id
    settings = get_user_settings(user_id)
    settings["speaker"] = spk
    save_user_settings(user_id, settings)
    page = get_user_page(user_id, spk)
    await callback.message.edit_text(
        build_status_text(settings),
        reply_markup=get_controls_keyboard(settings, page),
        parse_mode="Markdown",
    )
    await callback.answer(SPEAKERS[spk])


@router.callback_query(F.data == "cycle_mode")
async def on_cycle_mode(callback: CallbackQuery):
    user_id = callback.from_user.id
    settings = get_user_settings(user_id)
    page = get_user_page(user_id, settings["speaker"])
    idx = OUTPUT_MODE_ORDER.index(settings["output_mode"])
    settings["output_mode"] = OUTPUT_MODE_ORDER[(idx + 1) % len(OUTPUT_MODE_ORDER)]
    save_user_settings(user_id, settings)
    await callback.message.edit_text(
        build_status_text(settings),
        reply_markup=get_controls_keyboard(settings, page),
        parse_mode="Markdown",
    )
    await callback.answer(OUTPUT_MODES[settings["output_mode"]])


@router.callback_query(F.data == "reset_settings")
async def on_reset(callback: CallbackQuery):
    user_id = callback.from_user.id
    settings = DEFAULT_SETTINGS.copy()
    save_user_settings(user_id, settings)
    page = get_user_page(user_id, settings["speaker"])
    await callback.message.edit_text(
        build_status_text(settings),
        reply_markup=get_controls_keyboard(settings, page),
        parse_mode="Markdown",
    )
    await callback.answer("Сброшено")


@router.message(F.text)
async def handle_text(message: Message):
    if model_loading_error:
        await message.answer(f"❌ Ошибка инициализации модели: {model_loading_error}")
        return
    if tts_model is None:
        await message.answer("⏳ Нейросеть Silero ещё загружается в память, подожди 15–20 секунд и отправь текст снова.")
        return

    chunks = split_text_into_chunks(message.text, MAX_CHUNK_LEN)
    if not chunks:
        return

    user_id = message.from_user.id
    settings = get_user_settings(user_id)
    page = get_user_page(user_id, settings["speaker"])
    speaker = settings["speaker"]
    mode = settings["output_mode"]

    send_voice = mode in ("both", "voice")
    send_file = mode in ("both", "audio")
    total = len(chunks)
    kb = get_controls_keyboard(settings, page)

    status_msg = await message.answer(
        "🎙 Генерирую через Silero..."
        if total == 1
        else f"🎙 Разбито на {total} частей. Часть 1/{total}..."
    )

    try:
        for idx, chunk in enumerate(chunks, start=1):
            if total > 1:
                try:
                    await status_msg.edit_text(f"🎙 Часть {idx} из {total}...")
                except Exception:
                    pass

            audio_bytes, ext = await asyncio.to_thread(_synth_silero_audio, chunk, speaker)
            is_last = idx == total
            prefix = f"part{idx}_" if total > 1 else ""
            part_tag = f" ({idx}/{total})" if total > 1 else ""

            if send_voice:
                await message.answer_voice(
                    voice=BufferedInputFile(audio_bytes, filename=f"{prefix}voice.{ext}"),
                    caption=f"Часть {idx}/{total}" if total > 1 else None,
                    reply_markup=kb if (is_last and not send_file) else None,
                )

            if send_file:
                await message.answer_audio(
                    audio=BufferedInputFile(audio_bytes, filename=f"{prefix}silero.{ext}"),
                    title=f"{chunk[:35]}{part_tag}",
                    performer=SPEAKERS[speaker],
                    reply_markup=kb if is_last else None,
                )

        await status_msg.delete()
    except Exception as e:
        logging.exception("Ошибка Silero TTS")
        await status_msg.edit_text(f"Ошибка при озвучке: {e}")


async def health_check(request):
    return web.Response(text="Bot is alive!")


async def start_web_server():
    app = web.Application()
    app.router.add_get("/", health_check)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", PORT)
    await site.start()
    logging.info(f"Веб-сервер запущен на порту {PORT}")


async def main():
    if not BOT_TOKEN:
        raise ValueError("Не задана переменная окружения BOT_TOKEN!")

    init_db(DB_PATH)
    # 1. Сначала мгновенно открываем порт для Render
    await start_web_server()
    
    # 2. Запускаем скачивание и загрузку модели в фоне
    asyncio.create_task(load_model_background())

    bot = Bot(token=BOT_TOKEN)
    dp = Dispatcher()
    dp.include_router(router)

    await bot.delete_webhook(drop_pending_updates=True)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
