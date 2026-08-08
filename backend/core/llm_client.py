import os
import logging
import httpx
from typing import List
from langchain.schema import Document
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("rag.llm_client")


class LLMClient:
    def __init__(self):
        self.model = os.getenv("TYPHOON_MODEL", "typhoon-v2.1-12b-instruct")
        self.temperature = float(os.getenv("TYPHOON_TEMPERATURE", "0.2"))
        self.api_key = os.getenv("TYPHOON_API_KEY", "")
        self.api_url = os.getenv("TYPHOON_API_URL", "https://api.opentyphoon.ai/v1/chat/completions")

    async def generate_answer(self, query: str, context_docs: List[Document]) -> str:
        if not self.api_key:
            logger.warning("TYPHOON_API_KEY is not set.")
            return "ขออภัยครับ ยังไม่ได้ตั้งค่า TYPHOON_API_KEY ในระบบ"

        try:
            context = ""
            for i, doc in enumerate(context_docs):
                source = doc.metadata.get("source", "N/A")
                page = doc.metadata.get("page", "N/A")
                context += f"--- อ้างอิง #{i+1} (ไฟล์: {source}, หน้า: {page}) ---\n{doc.page_content}\n\n"

            system_prompt = (
                "คุณคือผู้ช่วย AI ที่ชาญฉลาดและเป็นมิตร คุณจะตอบคำถามโดยใช้ข้อมูลจากเอกสารที่ให้มาเท่านั้น "
                "กรุณาตอบเป็นภาษาไทยที่สุภาพและเข้าใจง่าย หากไม่พบข้อมูลที่เกี่ยวข้องในเอกสาร ให้บอกว่าไม่พบข้อมูลดังกล่าว "
                "อย่าแต่งเรื่องหรือใช้ข้อมูลจากภายนอกเอกสารที่ให้มา"
            )

            user_prompt = f"**เอกสารอ้างอิง:**\n{context}\n\n**คำถาม:**\n{query}\n\n**คำตอบ:**"

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]

            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }

            payload = {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": 1024
            }

            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(self.api_url, headers=headers, json=payload)
                response.raise_for_status()
                result = response.json()
                return result["choices"][0]["message"]["content"]

        except Exception as e:
            logger.error(f"Error calling Typhoon LLM: {e}")
            return f"ขออภัยครับ เกิดข้อผิดพลาดในการเรียกใช้ AI: {str(e)}"

