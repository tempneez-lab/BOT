# -*- coding: utf-8 -*-
import os
import sqlite3
import pandas as pd
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_google_genai import ChatGoogleGenerativeAI


class SmartRAG:
    def __init__(self, excel_path="clothes_data.xlsx"):
        self.excel_path = excel_path
        self.db_path = "clothes.db"
        self.index_path = "faiss_index.bin"

        # نموذج خفيف وفعال
        self.embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L12-v2")

        self._load_excel_to_db()
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row

        self.llm = self._create_gemini()
        self.chat_history = {}
        self.last_recommended = {}

        self._build_or_load_faiss()

    # ---------------------------
    def _safe_get(self, row, key):
        try:
            return row[key] if key in row.keys() else ""
        except:
            return ""

    # ---------------------------
    def _create_gemini(self):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("❌ ضع مفتاح Gemini API في GEMINI_API_KEY")
        return ChatGoogleGenerativeAI(
            api_key=api_key,
            model="gemini-2.0-flash",
            temperature=0.2,
            max_output_tokens=180
        )

    # ---------------------------
    def _load_excel_to_db(self):
        df = pd.read_excel(self.excel_path, engine="openpyxl", dtype=str)
        df = df.fillna("").astype(str)
        df.columns = [c.strip() for c in df.columns]
        df.to_sql("products", sqlite3.connect(self.db_path), if_exists="replace", index=False)

    # ---------------------------
    def _chunk(self, text, size=40):
        if not text:
            return []
        words = text.split()
        return [" ".join(words[i:i+size]) for i in range(0, len(words), size)]

    # ---------------------------
    def _get_product_texts(self):
        cursor = self.conn.execute("SELECT rowid, * FROM products")
        rows = cursor.fetchall()

        texts, ids = [], []
        for r in rows:
            name = self._safe_get(r, "اسم الصنف")
            model = self._safe_get(r, "اسم الموديل")
            desc = self._safe_get(r, "وصف تفصيلي للصنف")
            colors = self._safe_get(r, "الالوان المتوفرة")
            price = self._safe_get(r, "السعر تجزئة")

            # تعديل مهم جداً — استخدام العمود الحقيقي
            category = self._safe_get(r, "المجموعة الفرعية")

            chunks = self._chunk(desc, size=40)
            if not chunks:
                chunks = [""]

            for ch in chunks:
                text = (
                    f"{name} " * 2 + " | "
                    f"{model} | "
                    f"{ch} | "
                    f"فئة: {category} | "
                    f"ألوان: {colors} " * 2 + " | "
                    f"السعر: {price}"
                )
                texts.append(text)
                ids.append(r["rowid"])

        return texts, ids

    # ---------------------------
    def _build_or_load_faiss(self):
        if os.path.exists(self.index_path):
            self.index = faiss.read_index(self.index_path)
            self.product_ids = np.load("product_ids.npy")
        else:
            texts, ids = self._get_product_texts()
            embeddings = self.embedding_model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
            dim = embeddings.shape[1]
            index = faiss.IndexFlatIP(dim)
            index.add(embeddings)
            faiss.write_index(index, self.index_path)
            np.save("product_ids.npy", np.array(ids))
            self.index = index
            self.product_ids = np.array(ids)

    # ---------------------------
    def _detect_intent(self, msg):
        msg = msg.lower()
        if any(k in msg for k in ["سعر", "كم", "بكم"]):
            return "ask_price"
        if any(k in msg for k in ["لون", "ألوان", "ازرق", "أزرق", "احمر", "أحمر"]):
            return "ask_color"
        if any(k in msg for k in ["مقاس", "xl", "l ", "s ", "m "]):
            return "ask_size"
        if any(k in msg for k in ["زي", "نفس", "مشابه"]):
            return "same_type"
        return "general"

    # ---------------------------
    # تعديل مهم — استخدام "المجموعة الفرعية"
    def _get_category(self, r):
        return (self._safe_get(r, "المجموعة الفرعية") or "").strip().lower()

    # ---------------------------
    def _rerank(self, records, query, preferred_category=None):
        scored = []
        q = query.lower()

        for r in records:
            text = " ".join([
                self._safe_get(r, "اسم الصنف"),
                self._safe_get(r, "اسم الموديل"),
                self._safe_get(r, "وصف تفصيلي للصنف"),
                self._safe_get(r, "الالوان المتوفرة")
            ]).lower()

            score = sum(text.count(tok) for tok in q.split())

            if preferred_category:
                if preferred_category == self._get_category(r):
                    score += 2

            scored.append((score, r))

        scored.sort(reverse=True, key=lambda x: x[0])
        return [r for score, r in scored]

    # ---------------------------
    def _search_semantic(self, query, top_k=6, preferred_category=None):
        try:
            query_emb = self.embedding_model.encode([query], normalize_embeddings=True)
            scores, indices = self.index.search(np.array(query_emb, dtype=np.float32), top_k)
            semantic_ids = [int(self.product_ids[i]) for i in indices[0] if i < len(self.product_ids)]
        except:
            semantic_ids = []

        semantic_records = []
        if semantic_ids:
            placeholder = ",".join(["?"] * len(semantic_ids))
            cursor = self.conn.execute(
                f"SELECT * FROM products WHERE rowid IN ({placeholder})",
                semantic_ids
            )
            semantic_records = cursor.fetchall()

        # تعديل البحث بالكلمة المفتاحية
        keyword_matches = []
        for w in query.split():
            cursor = self.conn.execute(
                """
                SELECT * FROM products WHERE
                [اسم الصنف] LIKE ? OR
                [اسم الموديل] LIKE ? OR
                [الالوان المتوفرة] LIKE ? OR
                [المجموعة الفرعية] LIKE ?
                """,
                (f"%{w}%", f"%{w}%", f"%{w}%", f"%{w}%")
            )
            keyword_matches.extend(cursor.fetchall())

        combined = list({id(r): r for r in (semantic_records + keyword_matches)}.values())

        return self._rerank(combined, query, preferred_category)[:top_k]

    # ---------------------------
    def _format_products(self, records):
        items = []
        for r in records:
            name = self._safe_get(r, "اسم الصنف")
            price = self._safe_get(r, "السعر تجزئة")
            colors = self._safe_get(r, "الالوان المتوفرة")
            items.append(f"- {name} | السعر: {price} | الألوان: {colors}")
        return "\n".join(items) if items else "لا توجد منتجات مشابهة."

    # ---------------------------
    def _generate_reply(self, message, client_id):
        intent = self._detect_intent(message)

        history_list = self.chat_history.get(client_id, [])[-3:]
        history_text = "\n".join([f"العميل: {h['user']}\nالبوت: {h['assistant']}" for h in history_list])

        preferred_category = None
        if client_id in self.last_recommended and self.last_recommended[client_id]:
            preferred_category = self._get_category(self.last_recommended[client_id][0])

        records = self._search_semantic(message, top_k=6, preferred_category=preferred_category)
        self.last_recommended[client_id] = records

        products_text = self._format_products(records)

        prompt = f"""
السياق السابق:
{history_text}

النتائج الحالية:
{products_text}

طلب العميل: "{message}"

التعليمات:
- كن مختصر وواضح.
- إذا ذكر السعر/اللون/المقاس فاعتمد على النتائج السابقة.
- اعرض خيارين فقط دون مبالغة.
"""

        try:
            ans = self.llm.invoke(prompt)
            reply = ans.content.strip()
        except Exception:
            reply = products_text

        self.chat_history.setdefault(client_id, []).append(
            {"user": message, "assistant": reply}
        )
        return reply

    # ---------------------------
    def ask(self, message, client_id="default"):
        if any(w in message.lower() for w in ["هلا", "مرحبا", "السلام"]):
            reply = "أهلاً وسهلاً 👋 كيف أقدر أخدمك؟"
            self.chat_history.setdefault(client_id, []).append(
                {"user": message, "assistant": reply}
            )
            return reply

        return self._generate_reply(message, client_id)
