import os
import logging
import tempfile

from aiogram import Bot, Dispatcher, types
from aiogram.enums import ParseMode
from dotenv import load_dotenv
from mistralai import Mistral
from langchain.text_splitter import RecursiveCharacterTextSplitter

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
MODEL_NAME = os.getenv("MISTRAL_MODEL", "mistral-large-latest")

CHUNK_SIZE_CHARS = int(os.getenv("CHUNK_SIZE_CHARS", "4000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
SHORT_TEXT_WORDS = int(os.getenv("SHORT_TEXT_WORDS", "1500"))

if not MISTRAL_API_KEY or not TELEGRAM_TOKEN:
    raise RuntimeError("Установите MISTRAL_API_KEY и TELEGRAM_TOKEN в окружении")

llm_client = Mistral(api_key=MISTRAL_API_KEY)

SYSTEM_PROMPT = (
    "Make a short summary of the text.\n"
    "Make your output in russian.\n"
    "Do not insert any introductory information from yourself into your output message."
)
USER_PROMPT = "Text:\n{}"
SAMPLING_PARAMETERS = {"temperature": 0.1, "max_tokens": 512}

bot = Bot(token=TELEGRAM_TOKEN)
dispatcher = Dispatcher()

async def make_summary(text: str) -> str:
    chat_response = await llm_client.chat.complete_async(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT.format(text)},
        ],
        **SAMPLING_PARAMETERS
    )
    return chat_response.choices[0].message.content


async def summarize_recursive(text: str, max_iters: int = 3) -> str:
    current = text
    for it in range(max_iters):
        words_count = len(current.split())
        logger.info("Summarize iter %d: %d words", it + 1, words_count)
        if words_count <= SHORT_TEXT_WORDS:
            logger.info("Text short enough -> single pass")
            return await make_summary(current)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE_CHARS,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=len
        )
        chunks = splitter.split_text(current)
        logger.info("Split into %d chunks", len(chunks))
        summaries = []
        for idx, ch in enumerate(chunks, start=1):
            logger.info("Summarizing chunk %d/%d (chars=%d)", idx, len(chunks), len(ch))
            try:
                s = await make_summary(ch)
            except Exception as e:
                logger.exception("Error summarizing chunk %d: %s", idx, e)
                s = ""
            summaries.append(s.strip())
        combined = "\n\n".join([s for s in summaries if s])
        if not combined.strip():
            raise RuntimeError("Не удалось получить промежуточные сводки (все пустые).")
        if len(combined.split()) <= SHORT_TEXT_WORDS:
            logger.info("Combined summaries short enough -> finalizing")
            return await make_summary(combined)
        current = combined
    logger.info("Max iterations reached, doing final summarize")
    return await make_summary(current)

@dispatcher.message()
async def handle_message(msg: types.Message):
    if msg.document:
        file_id = msg.document.file_id
        print(file_id)
        tmp_in = tempfile.NamedTemporaryFile(delete=False, suffix=".txt")
        tmp_in_path = tmp_in.name
        tmp_in.close()
        await msg.reply("Скачиваю файл...")
        await Bot.download(bot, file_id, tmp_in_path, 120)
        with open(tmp_in_path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    elif msg.text:
        text = msg.text
    else:
        await msg.reply("Пожалуйста, отправь текст или .txt файл.")
        return

    await msg.reply("Обрабатываю текст, подожди некоторое время...")
    try:
        summary = await summarize_recursive(text)
    except BaseException as e:
        logger.exception("Ошибка при суммаризации: %s", e)
        await msg.reply(f"Ошибка при суммаризации: {e}")
        return

    await msg.reply(text=summary, parse_mode=ParseMode.MARKDOWN)

if __name__ == "__main__":
    logger.info("Запускаю бота...")
    dispatcher.run_polling(bot)
