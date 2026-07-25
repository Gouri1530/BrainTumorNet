import sqlite3

conn = sqlite3.connect("patients.db")
cursor = conn.cursor()

# Doctors table
cursor.execute('''
    CREATE TABLE IF NOT EXISTS doctors (
        id       INTEGER PRIMARY KEY AUTOINCREMENT,
        name     TEXT NOT NULL,
        username TEXT NOT NULL UNIQUE,
        password TEXT NOT NULL
    )
''')

# ✅ UPDATED Patients table
cursor.execute('''
    CREATE TABLE IF NOT EXISTS patients (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        name         TEXT NOT NULL,
        age          TEXT NOT NULL,
        gender       TEXT NOT NULL,
        contact      TEXT NOT NULL UNIQUE,
        email        TEXT,
        aadhaar      TEXT,
        blood_group  TEXT,
        created_date TEXT DEFAULT (date('now'))
    )
''')

# Default doctors
cursor.execute("SELECT COUNT(*) FROM doctors")
count = cursor.fetchone()[0]

if count == 0:
    doctors = [
        ("Dr. Rajesh Kumar",  "doctor1", "doctor123"),
        ("Dr. Priya Sharma",  "doctor2", "doctor123"),
        ("Dr. Amit Patil",    "doctor3", "doctor123"),
        ("Dr. Sunita Desai",  "doctor4", "doctor123"),
        ("Dr. Vikram Singh",  "doctor5", "doctor123"),
    ]
    cursor.executemany(
        "INSERT INTO doctors(name, username, password) VALUES(?,?,?)",
        doctors
    )
    print("✅ Default doctors added!")

conn.commit()
conn.close()
print("✅ Fresh database ready!")