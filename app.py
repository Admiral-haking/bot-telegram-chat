"""Telegram bot powered by OpenAI's GPT-5 with advanced capabilities."""
from __future__ import annotations

import asyncio
import base64
import io
import logging
import os
from collections import defaultdict, deque
from typing import Deque, Dict, List, Optional

import requests
from dotenv import load_dotenv
from gtts import gTTS
from openai import OpenAI
from telegram import Update
from telegram.constants import ChatAction, ParseMode
from telegram.error import BadRequest
from telegram.ext import (
    AIORateLimiter,
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

# ----------------------------------------------------------------------------
# Environment setup and global configuration
# ----------------------------------------------------------------------------

load_dotenv()

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not TELEGRAM_BOT_TOKEN or not OPENAI_API_KEY:
    raise RuntimeError(
        "Both TELEGRAM_BOT_TOKEN and OPENAI_API_KEY must be provided via the environment."
    )

GPT_MODEL = "gpt-5.0"
TRANSCRIPTION_MODEL = "gpt-4o-mini-transcribe"

client = OpenAI(api_key=OPENAI_API_KEY)

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

conversation_history: Dict[int, Deque[Dict[str, object]]] = defaultdict(
    lambda: deque(maxlen=20)
)

# ----------------------------------------------------------------------------
# Utility functions
# ----------------------------------------------------------------------------


def build_user_message(content: str, image_b64: Optional[str] = None) -> Dict[str, object]:
    parts: List[Dict[str, object]] = [{"type": "input_text", "text": content}]
    if image_b64:
        parts.append({"type": "input_image", "image_base64": image_b64})
    return {"role": "user", "content": parts}


def build_assistant_message(content: str) -> Dict[str, object]:
    return {"role": "assistant", "content": [{"type": "output_text", "text": content}]}


async def stream_response(
    messages: List[Dict[str, object]],
    on_text_chunk,
) -> str:
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    result_holder: Dict[str, str] = {}

    def worker() -> None:
        try:
            with client.responses.stream(
                model=GPT_MODEL,
                input=messages,
                temperature=0.7,
            ) as stream:
                for event in stream:
                    if event.type == "response.output_text.delta":
                        delta_value = getattr(event, 'delta', '')
                        if hasattr(delta_value, 'text'):
                            delta = delta_value.text
                        else:
                            delta = delta_value
                        if delta:
                            loop.call_soon_threadsafe(queue.put_nowait, ('delta', delta))
                    elif event.type == "response.error":
                        loop.call_soon_threadsafe(queue.put_nowait, ("error", event.error.message))
                final_response = stream.get_final_response()
        except Exception as exc:  # pragma: no cover - defensive logging
            logger.exception("Failed streaming response: %s", exc)
            loop.call_soon_threadsafe(queue.put_nowait, ("error", str(exc)))
            loop.call_soon_threadsafe(queue.put_nowait, ("done", None))
            return

        output_text = getattr(final_response, "output_text", None)
        if output_text:
            result_holder["text"] = output_text
        else:
            texts: List[str] = []
            for item in getattr(final_response, "output", []) or []:
                for content in getattr(item, "content", []) or []:
                    if hasattr(content, "text") and content.text:
                        texts.append(content.text)
            result_holder["text"] = "".join(texts)
        loop.call_soon_threadsafe(queue.put_nowait, ("done", None))

    worker_future = loop.run_in_executor(None, worker)

    assembled_text = ""
    while True:
        kind, payload = await queue.get()
        if kind == "delta":
            assembled_text += payload
            await on_text_chunk(assembled_text)
        elif kind == "error":
            raise RuntimeError(payload)
        elif kind == "done":
            break

    await worker_future
    return result_holder.get("text", assembled_text)


async def ensure_placeholder_message(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> int:
    placeholder = await update.effective_chat.send_message("🤔 Thinking…")
    return placeholder.message_id


async def download_file(file_url: str) -> bytes:
    response = requests.get(file_url, timeout=60)
    response.raise_for_status()
    return response.content


def summarise_file_prompt(file_name: str, content: bytes) -> str:
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        text = content.decode("latin-1", errors="ignore")
    snippet = text[:4000]
    return (
        f"The user uploaded a file named {file_name}. "
        "Summarise the content, list the key ideas, and mention any action items.\n\n"
        f"Snippet (truncated to 4000 characters):\n{snippet}"
    )


async def append_user_message(user_id: int, message: Dict[str, object]) -> None:
    conversation_history[user_id].append(message)


async def append_assistant_message(user_id: int, content: str) -> None:
    conversation_history[user_id].append(build_assistant_message(content))


async def speak_text(text: str) -> io.BytesIO:
    buffer = io.BytesIO()
    tts = gTTS(text=text, lang="en")
    tts.write_to_fp(buffer)
    buffer.seek(0)
    buffer.name = "response.mp3"
    return buffer


def history_with_user_message(user_id: int, message: Dict[str, object]) -> List[Dict[str, object]]:
    history = list(conversation_history[user_id])
    history.append(message)
    return history


async def safe_edit(
    context: ContextTypes.DEFAULT_TYPE,
    chat_id: int,
    message_id: int,
    text: str,
    *,
    allow_markdown: bool = True,
) -> None:
    try:
        if allow_markdown:
            await context.bot.edit_message_text(
                chat_id=chat_id,
                message_id=message_id,
                text=text,
                parse_mode=ParseMode.MARKDOWN,
            )
            return
        raise BadRequest("force fallback")
    except BadRequest:
        await context.bot.edit_message_text(
            chat_id=chat_id,
            message_id=message_id,
            text=text,
        )


async def respond_with_openai(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    user_message: Dict[str, object],
    speak_reply: bool = False,
) -> None:
    user_id = update.effective_user.id
    messages = history_with_user_message(user_id, user_message)
    placeholder_id = await ensure_placeholder_message(update, context)

    async def edit_placeholder(new_text: str) -> None:
        await safe_edit(
            context,
            update.effective_chat.id,
            placeholder_id,
            new_text,
        )

    try:
        response_text = await stream_response(messages, edit_placeholder)
    except Exception as exc:
        logger.exception("Failed to generate response: %s", exc)
        await safe_edit(
            context,
            update.effective_chat.id,
            placeholder_id,
            "⚠️ Sorry, I ran into an error while thinking.",
            allow_markdown=False,
        )
        return

    await safe_edit(
        context,
        update.effective_chat.id,
        placeholder_id,
        response_text,
    )

    await append_user_message(user_id, user_message)
    await append_assistant_message(user_id, response_text)

    if speak_reply:
        voice_fp = await speak_text(response_text)
        await update.effective_chat.send_audio(voice_fp, filename="response.mp3")


# ----------------------------------------------------------------------------
# Telegram handlers
# ----------------------------------------------------------------------------


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Hi! I'm your GPT-5 assistant. Send me a message, file, photo, or voice note and "
        "I'll help you with smart replies, summaries, and even spoken responses!"
    )


async def clear(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    conversation_history[user_id].clear()
    await update.message.reply_text("Your conversation history has been cleared.")


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message:
        return

    user_text = update.message.text
    message = build_user_message(user_text)
    await respond_with_openai(update, context, message)


async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.message
    if not message or not message.document:
        return

    document = message.document
    file = await document.get_file()
    content = await asyncio.get_running_loop().run_in_executor(None, download_file, file.file_path)

    prompt = summarise_file_prompt(document.file_name or "document", content)
    user_message = build_user_message(prompt)
    await respond_with_openai(update, context, user_message)


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.message
    if not message or not message.photo:
        return

    photo = message.photo[-1]
    file = await photo.get_file()
    content = await asyncio.get_running_loop().run_in_executor(None, download_file, file.file_path)
    image_b64 = base64.b64encode(content).decode("utf-8")

    prompt = "Please describe the attached image in detail and highlight any notable elements."
    user_message = build_user_message(prompt, image_b64=image_b64)
    await respond_with_openai(update, context, user_message)


async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.message
    if not message or not message.voice:
        return

    voice = message.voice

    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action=ChatAction.RECORD_AUDIO)

    file = await voice.get_file()
    content = await asyncio.get_running_loop().run_in_executor(None, download_file, file.file_path)

    audio_stream = io.BytesIO(content)
    audio_stream.name = "voice.ogg"

    transcription = client.audio.transcriptions.create(
        model=TRANSCRIPTION_MODEL,
        file=audio_stream,
    )
    transcribed_text = transcription.text

    user_message = build_user_message(f"Voice message transcription: {transcribed_text}")
    await respond_with_openai(update, context, user_message, speak_reply=True)


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.error("Update %s caused error %s", update, context.error)


# ----------------------------------------------------------------------------
# Application bootstrap
# ----------------------------------------------------------------------------


def main() -> None:
    application = (
        Application.builder()
        .token(TELEGRAM_BOT_TOKEN)
        .rate_limiter(AIORateLimiter())
        .build()
    )

    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("clear", clear))

    application.add_handler(MessageHandler(filters.VOICE, handle_voice))
    application.add_handler(MessageHandler(filters.Document.ALL, handle_document))
    application.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))

    application.add_error_handler(error_handler)

    logger.info("Bot is starting. Listening for messages…")
    application.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
