
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from app.core.generator import NovelGenerator

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="AI Novel Writer")

generator = None


class GenerateRequest(BaseModel):
    title: str = ""
    task: str = "generate"
    chapter: str = ""
    context: str = ""
    prompt: str
    length: str = "2000"


@app.get("/")
def home():
    return FileResponse(BASE_DIR / "web" / "index.html")


@app.post("/api/generate")
def generate(data: GenerateRequest):
    global generator

    try:
        if generator is None:
            generator = NovelGenerator()

        prompt = f"""
小说名称：{data.title}
章节信息：{data.chapter}
目标字数：约 {data.length} 字

小说背景、世界观和人物设定：
{data.context}

本次创作要求：
{data.prompt}
"""

        if data.task == "summary":
            content = generator.generate_summary(prompt)

        elif data.task == "outline":
            content = generator.generate_outline(
                novel_title=data.title,
                chapter_content=prompt,
                is_chapter=True
            )

        else:
            content = generator.generate_content(prompt)

        return {"content": content}

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
