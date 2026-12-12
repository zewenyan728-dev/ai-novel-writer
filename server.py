
import logging
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from app.core.generator import NovelGenerator


load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="AI Novel Writer")

generator = None


class GenerateRequest(BaseModel):
    title: str = ""
    task: str = "generate"
    chapter: str = ""
    context: str = ""
    prompt: str = ""
    content: Optional[str] = None
    length: str = "2000"


def get_generator():
    global generator

    if generator is None:
        generator = NovelGenerator()

    return generator


@app.get("/")
def home():
    index_file = BASE_DIR / "web" / "index.html"

    if not index_file.exists():
        raise HTTPException(
            status_code=404,
            detail="网页文件不存在"
        )

    return FileResponse(index_file)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/generate")
def generate(data: GenerateRequest):
    try:
        novel_generator = get_generator()
        task = data.task.strip().lower()

        # 1. 续写小说
        if task == "continue":
            if not data.content or not data.content.strip():
                raise HTTPException(
                    status_code=400,
                    detail="请先提供需要续写的小说正文"
                )

            continue_prompt = f"""
你是一名专业的长篇小说续写助手。

请严格依据下面的原文继续创作。

小说名称：{data.title}
章节信息：{data.chapter}

世界观和人物设定：
{data.context}

原文内容：
{data.content}

续写要求：
{data.prompt}

目标字数：约 {data.length} 字。

要求：
1. 从原文结束的位置自然续写。
2. 不要重复原文内容。
3. 保持人物性格、世界观和剧情逻辑一致。
4. 不要擅自改变已有设定。
5. 直接输出续写正文。
"""

            result = novel_generator.generate_content(
                continue_prompt
            )

        # 2. 生成摘要
        elif task == "summary":
            source_content = data.content or data.prompt

            if not source_content.strip():
                raise HTTPException(
                    status_code=400,
                    detail="请先提供需要总结的小说正文"
                )

            result = novel_generator.generate_summary(
                source_content
            )

        # 3. 生成大纲
        elif task == "outline":
            outline_input = f"""
小说名称：{data.title}

世界观、背景和人物设定：
{data.context}

章节信息：
{data.chapter}

补充要求：
{data.prompt}
"""

            is_chapter = bool(data.chapter.strip())

            result = novel_generator.generate_outline(
                novel_title=data.title or "未命名小说",
                chapter_content=outline_input,
                is_chapter=is_chapter
            )

        # 4. 生成新章节
        elif task == "generate":
            if not data.prompt.strip():
                raise HTTPException(
                    status_code=400,
                    detail="请填写本次创作要求"
                )

            generation_prompt = f"""
小说名称：{data.title}

章节信息：{data.chapter}

目标字数：约 {data.length} 字

小说背景、世界观和人物设定：
{data.context}

本次创作要求：
{data.prompt}

请按照目标字数完成创作，保持剧情连贯，
不要擅自改变已有设定。
"""

            result = novel_generator.generate_content(
                generation_prompt
            )

        else:
            raise HTTPException(
                status_code=400,
                detail="不支持的创作任务类型"
            )

        return {"content": result}

    except HTTPException:
        raise

    except Exception:
        logger.exception("小说生成请求失败")

        raise HTTPException(
            status_code=500,
            detail="生成失败，请检查 Gemini API 配置或稍后重试"
        )
