
    def _generate_zhipu(self, prompt: str) -> str:
        """调用智谱 Chat Completions API"""

        url = self.base_url + "/chat/completions"

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": 0.8,
            "top_p": 0.95,
            "max_tokens": 16384,
            "reasoning_effort": "low",
            "stream": False
        }

        request = urllib.request.Request(
            url=url,
            data=json.dumps(
                payload,
                ensure_ascii=False
            ).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            },
            method="POST"
        )

        try:
            with urllib.request.urlopen(
                request,
                timeout=300
            ) as response:
                raw_data = response.read().decode("utf-8")
                result_data = json.loads(raw_data)

            choices = result_data.get("choices", [])

            if not choices:
                logger.error(
                    "智谱返回无 choices，响应字段：%s",
                    list(result_data.keys())
                )
                raise RuntimeError(
                    "智谱没有返回 choices，请检查模型和 API 配置"
                )

            choice = choices[0]
            message = choice.get("message") or {}

            content = message.get("content")
            reasoning = message.get("reasoning_content")

            logger.info(
                "智谱响应诊断：finish_reason=%s, "
                "content_type=%s, content_length=%s, "
                "reasoning_length=%s, usage=%s",
                choice.get("finish_reason"),
                type(content).__name__,
                len(content) if isinstance(content, (str, list)) else 0,
                len(reasoning) if isinstance(reasoning, str) else 0,
                result_data.get("usage", {})
            )

            # 兼容字符串形式
            if isinstance(content, str):
                final_text = content.strip()

            # 兼容多模态列表形式
            elif isinstance(content, list):
                text_parts = []

                for item in content:
                    if isinstance(item, dict):
                        if item.get("type") == "text":
                            text_parts.append(
                                item.get("text", "")
                            )
                        elif "text" in item:
                            text_parts.append(
                                item.get("text", "")
                            )

                final_text = "".join(text_parts).strip()

            else:
                final_text = ""

            if not final_text:
                finish_reason = choice.get(
                    "finish_reason", "unknown"
                )

                usage = result_data.get("usage", {})

                logger.error(
                    "智谱最终回答为空。finish_reason=%s, "
                    "reasoning_length=%s, usage=%s, message_keys=%s",
                    finish_reason,
                    len(reasoning) if isinstance(reasoning, str) else 0,
                    usage,
                    list(message.keys())
                )

                raise RuntimeError(
                    f"智谱未返回正式文本。"
                    f"结束原因：{finish_reason}；"
                    f"Token使用情况：{usage}。"
                    f"请检查输出预算和模型响应。"
                )

            logger.info(
                "智谱生成成功，正文长度：%s",
                len(final_text)
            )

            return final_text

        except urllib.error.HTTPError as e:
            error_body = e.read().decode(
                "utf-8", errors="replace"
            )

            logger.error(
                "智谱 API HTTP 错误 %s：%s",
                e.code,
                error_body[:2000]
            )

            raise RuntimeError(
                f"智谱 API 请求失败，HTTP {e.code}："
                f"{error_body[:1000]}"
            ) from e

        except urllib.error.URLError as e:
            logger.exception("智谱 API 网络连接失败")

            raise RuntimeError(
                f"无法连接智谱 API：{e.reason}"
            ) from e
