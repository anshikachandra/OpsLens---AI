
import sqlite3
from datetime import datetime

DB_PATH = "opslens_history.db"


def initialize_database():
    connection = sqlite3.connect(DB_PATH)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS incidents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            description TEXT NOT NULL,
            category TEXT NOT NULL,
            priority TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    connection.commit()
    connection.close()


def save_incident(description, category, priority):
    connection = sqlite3.connect(DB_PATH)

    connection.execute("""
        INSERT INTO incidents
        (description, category, priority, created_at)
        VALUES (?, ?, ?, ?)
    """, (
        description,
        category,
        priority,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    connection.commit()
    connection.close()


def get_incident_history():
    connection = sqlite3.connect(DB_PATH)

    cursor = connection.execute("""
        SELECT id, description, category, priority, created_at
        FROM incidents
        ORDER BY id DESC
    """)

    rows = cursor.fetchall()
    connection.close()

    return rows
