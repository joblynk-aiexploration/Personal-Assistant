import os
from datetime import date

import psycopg2

DB_URL = os.getenv("DATABASE_URL", "")


def _conn():
    if not DB_URL:
        return None
    return psycopg2.connect(DB_URL)


def get_memory_bullets(user_key: str, limit: int = 5) -> list[str]:
    conn = _conn()
    if not conn:
        return []
    try:
        with conn, conn.cursor() as cur:
            cur.execute(
                """
                select summary
                from call_memory_summaries
                where user_key=%s
                order by created_at desc
                limit %s
                """,
                (user_key, limit),
            )
            return [r[0] for r in cur.fetchall()]
    finally:
        conn.close()


def save_summary(user_key: str, summary: str):
    conn = _conn()
    if not conn:
        return
    try:
        with conn, conn.cursor() as cur:
            cur.execute(
                "insert into call_memory_summaries(user_key, summary) values (%s, %s)",
                (user_key, summary[:1000]),
            )
    finally:
        conn.close()


def get_daily_profile(user_key: str) -> dict:
    conn = _conn()
    if not conn:
        return {}
    try:
        with conn, conn.cursor() as cur:
            cur.execute(
                """
                select display_name, timezone, goals, preferences
                from assistant_profile
                where user_key=%s
                order by updated_at desc nulls last, created_at desc
                limit 1
                """,
                (user_key,),
            )
            row = cur.fetchone()
            if not row:
                return {}
            return {
                "display_name": row[0] or "",
                "timezone": row[1] or "",
                "goals": row[2] or "",
                "preferences": row[3] or "",
            }
    finally:
        conn.close()


def was_daily_prompt_sent(user_key: str) -> bool:
    marker = f"DAILY_PROMPT_SENT:{date.today().isoformat()}"
    conn = _conn()
    if not conn:
        return False
    try:
        with conn, conn.cursor() as cur:
            cur.execute(
                """
                select 1 from call_memory_summaries
                where user_key=%s and summary=%s
                limit 1
                """,
                (user_key, marker),
            )
            return bool(cur.fetchone())
    finally:
        conn.close()


def mark_daily_prompt_sent(user_key: str):
    marker = f"DAILY_PROMPT_SENT:{date.today().isoformat()}"
    save_summary(user_key, marker)
