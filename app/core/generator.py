
import os
import json
import logging
from typing import Optional, Dict, Any

from google import genai
from dotenv import load_dotenv


logger = logging.getLogger(__name__)


class NovelGenerator:
    def __init__(self):
        """初始化 Gemini 小说生成器"""
        load_dotenv()

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("未找到 GEMINI_API_KEY 环境变量")

        self.client = genai.Client(api_key=api_key)

        # 使用 Google 官方文档中的模型示例
        self.model = "gemini-4-hydrogen"

    def _generate(self, prompt: str) -> str:
        """统一调用 Gemini Interactions API"""
        try:
            interaction = self.client.interactions.create(
                model=self.model,
                input=prompt
            )

            result = interaction.output_text

            if not result:
                raise RuntimeError("Gemini 返回了空内容")

            return result.strip()

        except Exception:
            logger.exception("Gemini 内容生成失败")
            raise

    def generate_content(
        self,
        prompt: str,
        context: Optional[Dict[str, Any]] = None
    ) -> str:
        """生成小说正文"""

        base_prompt = """
你是一名专业的长篇小说创作助手。

写作要求：
1. 保持情节连贯，人物性格和行为逻辑一致。
2. 注重环境、动作、心理和对话描写。
3. 遵守用户提供的世界观、人物设定和剧情约束。
4. 不要擅自改变已经确定的设定。
5. 不要重复前文已经发生的剧情。
6. 以正式小说正文的形式输出，不要解释创作过程。

角色标记规则：
- 新角色首次出场：〖角色名：性格特征、外貌特征、身份背景〗
- 已有角色再次出场：〖角色名〗
- 重要剧情转折：使用《情节》标记。

以下是本次创作任务：
"""

        full_prompt = self._build_prompt(
            base_prompt + "\n" + prompt,
            context
        )

        return self._generate(full_prompt)

    def _build_prompt(
        self,
        prompt: str,
        context: Optional[Dict[str, Any]] = None
    ) -> str:
        """组合小说背景、章节和人物上下文"""

        if not context:
            return prompt

        context_prompt = []

        outline = context.get("novel_outline")
        if outline:
            context_prompt.append(
                f"小说整体大纲：\n{outline}"
            )

        chapter = context.get("current_chapter")
        if isinstance(chapter, dict):
            chapter_number = chapter.get("chapter_number", "")
            title = chapter.get("title", "")
            chapter_outline = chapter.get("outline", "暂无大纲")

            context_prompt.append(
                f"当前章节：第{chapter_number}章 {title}\n"
                f"章节大纲：\n{chapter_outline}"
            )
        elif isinstance(chapter, str) and chapter:
            context_prompt.append(
                f"当前章节信息：\n{chapter}"
            )

        summaries = context.get("previous_summaries", [])
        if summaries:
            sorted_summaries = sorted(
                summaries,
                key=lambda item: item.get("chapter_number", 0)
            )

            summary_text = ["之前章节摘要："]

            for item in sorted_summaries:
                summary_text.append(
                    f"第{item.get('chapter_number', '?')}章："
                    f"{item.get('summary', '')}"
                )

            context_prompt.append("\n".join(summary_text))

        characters = context.get("characters", [])
        if characters:
            character_text = ["已有角色设定："]

            for char in characters:
                if not isinstance(char, dict):
                    continue

                name = char.get("name", "未知角色")
                description = char.get("description", "")
                characteristics = char.get("characteristics", "")

                character_text.append(
                    f"- {name}：{description} {characteristics}"
                )

            context_prompt.append("\n".join(character_text))

        return "\n\n".join(context_prompt + [prompt])

    def generate_summary(self, content: str) -> str:
        """生成章节或小说摘要"""

        prompt = f"""
请为以下小说内容生成摘要。

要求：
1. 提炼关键事件和剧情发展。
2. 保留重要人物及其关系变化。
3. 保留重要伏笔、冲突和未解决的问题。
4. 不要添加原文中不存在的情节。
5. 语言简洁清晰，方便后续章节引用。

小说内容：
{content}

请直接输出摘要。
"""

        return self._generate(prompt)

    def generate_outline(
        self,
        novel_title: str = None,
        chapter_content: str = None,
        is_chapter: bool = False
    ) -> str:
        """生成整体小说大纲或章节大纲"""

        if is_chapter:
            if not chapter_content:
                raise ValueError("生成章节大纲需要提供章节内容")

            prompt = f"""
请根据以下内容生成详细的章节大纲。

大纲应包含：
1. 本章主要内容和目标。
2. 关键场景及其发展顺序。
3. 主要人物的行动和变化。
4. 重要冲突与转折。
5. 与整体故事的关联。
6. 需要重点描写的细节。

章节内容：
{chapter_content}

请直接输出章节大纲。
"""

        else:
            if not novel_title:
                raise ValueError("生成小说大纲需要提供小说标题")

            prompt = f"""
请为小说《{novel_title}》设计详细的整体大纲。

要求包含：
1. 世界观和核心设定。
2. 故事背景与主要矛盾。
3. 主线剧情和阶段划分。
4. 主要人物及其成长轨迹。
5. 重要剧情转折。
6. 长期伏笔和伏笔回收方向。
7. 故事主题与结局方向。

要求逻辑严密，适合长篇连载小说。

请直接输出大纲。
"""

        return self._generate(prompt)

    def extract_characters(self, content: str) -> list:
        """从小说内容中提取角色信息"""

        prompt = f"""
请分析以下小说内容，提取使用〖〗标记的角色。

只返回严格合法的 JSON 数组，不要使用 Markdown 代码块，
也不要添加任何解释。

每个角色必须包含：
- name：角色名称
- description：性格和外貌特征
- characteristics：身份背景
- role_type：只能是主角、配角、反派之一

如果没有发现有效角色，返回空数组 []。

小说内容：
{content}
"""

        try:
            response_text = self._generate(prompt)

            # 兼容模型偶尔返回的 Markdown 代码块
            response_text = response_text.strip()

            if response_text.startswith("```"):
                lines = response_text.splitlines()

                if lines and lines[0].startswith("```"):
                    lines = lines[1:]

                if lines and lines[-1].strip() == "```":
                    lines = lines[:-1]

                response_text = "\n".join(lines).strip()

            characters = json.loads(response_text)

            if not isinstance(characters, list):
                logger.warning("角色提取结果不是 JSON 数组")
                return []

            valid_characters = []

            for char in characters:
                if not isinstance(char, dict):
                    continue

                required_fields = [
                    "name",
                    "description",
                    "characteristics",
                    "role_type"
                ]

                if not all(
                    field in char for field in required_fields
                ):
                    continue

                if char["role_type"] not in [
                    "主角",
                    "配角",
                    "反派"
                ]:
                    char["role_type"] = "配角"

                valid_characters.append(char)

            return valid_characters

        except json.JSONDecodeError:
            logger.exception("角色提取结果无法解析为 JSON")
            return []

        except Exception:
            logger.exception("角色提取失败")
            return []
