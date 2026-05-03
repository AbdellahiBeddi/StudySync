# main.py

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import psycopg2
from psycopg2.extras import RealDictCursor
from agent import run_agent
from agent_reasoning import build_reasoning_narrative, negotiate_plan
import os
import shutil
from fastapi import File, UploadFile
from syllabus_parser import process_syllabus

# Database connection


def get_db():
    return psycopg2.connect(
        host     = "localhost",
        database = "mini_agent",
        user     = "postgres",
        password = "123456789",
        cursor_factory = RealDictCursor
    )

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI()

# This allows HTML file to call the API from the browser
app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

# ---------------------------------------------------------------------------
# Request models
# Pydantic validates the incoming JSON automatically
# ---------------------------------------------------------------------------
class DraftPlanRequest(BaseModel):
    user_id: int

class ConfirmPlanRequest(BaseModel):
    user_id:  int
    calendar: list

class NegotiateRequest(BaseModel):
    user_id: int
    message: str
    draft:   dict

class NewUser(BaseModel):
    name:     str
    email:    str
    password: str
    sport:    Optional[str] = None

class LoginRequest(BaseModel):
    email:    str
    password: str

class ChatRequest(BaseModel):
    user_id: int
    message: str

# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.post("/syllabus/upload/{user_id}")
async def upload_syllabus(user_id: int, file: UploadFile = File(...)):
    """
    Accepts a PDF syllabus upload.
    Extracts course info, deadlines, and topics automatically.
    Saves everything to database.
    Returns summary of what was extracted.
    """
 
    # Validate file type
    if not file.filename.endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are accepted."
        )
 
    # Save uploaded file temporarily
    upload_dir = "uploads"
    os.makedirs(upload_dir, exist_ok=True)
    temp_path  = os.path.join(upload_dir, f"syllabus_{user_id}.pdf")
 
    try:
        with open(temp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Could not save file: {str(e)}"
        )
 
    # Process syllabus
    db = get_db()
    try:
        result = process_syllabus(
            pdf_path = temp_path,
            user_id  = user_id,
            db       = db,
        )
    finally:
        db.close()
        # Clean up temp file
        if os.path.exists(temp_path):
            os.remove(temp_path)
 
    if "error" in result:
        raise HTTPException(
            status_code=500,
            detail=result["error"]
        )
 
    return result
 
 
# 3. Add this endpoint to get all deadlines for a user:
 
@app.get("/deadlines/{user_id}")
def get_deadlines(user_id: int):
    """Returns all deadlines for a user across all courses."""
    db  = get_db()
    cur = db.cursor()
 
    cur.execute("""
        SELECT
            d.deadline_id,
            d.title,
            d.deadline_date,
            d.type,
            d.topics,
            c.course_name,
            c.course_id
        FROM deadlines d
        JOIN courses c ON d.course_id = c.course_id
        WHERE d.user_id = %s
        ORDER BY d.deadline_date ASC NULLS LAST
    """, (user_id,))
 
    rows = cur.fetchall()
    cur.close()
    db.close()
 
    return {
        "deadlines": [
            {
                "deadline_id":   r["deadline_id"],
                "title":         r["title"],
                "deadline_date": r["deadline_date"].isoformat()
                                 if r["deadline_date"] else None,
                "type":          r["type"],
                "topics":        r.get("topics", None),
                "course_name":   r["course_name"],
                "course_id":     r["course_id"],
            }
            for r in rows
        ]
    }
 
 
# 4. Add this endpoint to delete a deadline:
 
@app.delete("/deadlines/{deadline_id}")
def delete_deadline(deadline_id: int):
    db  = get_db()
    cur = db.cursor()
    cur.execute(
        "DELETE FROM deadlines WHERE deadline_id = %s",
        (deadline_id,)
    )
    db.commit()
    cur.close()
    db.close()
    return {"status": "deleted"}
@app.get("/plan/{user_id}")
def get_plan(user_id: int):
    db  = get_db()
    cur = db.cursor()

    # Fetch user
    cur.execute("SELECT * FROM users WHERE user_id = %s", (user_id,))
    user = cur.fetchone()

    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # Fetch courses
    cur.execute("""
        SELECT course_name, exam_date, topics
        FROM courses
        WHERE user_id = %s
        ORDER BY exam_date ASC
    """, (user_id,))
    courses = cur.fetchall()

    # Fetch deadlines
    from datetime import date as date_type
    cur.execute("""
        SELECT d.title, d.deadline_date, d.type, d.topics, d.course_id,
               c.course_name
        FROM deadlines d
        JOIN courses c ON d.course_id = c.course_id
        WHERE d.user_id = %s AND d.deadline_date >= %s
        ORDER BY d.deadline_date ASC
    """, (user_id, date_type.today()))
    deadlines = cur.fetchall()

    # Build the calendar
    from agent import (
        check_constraints, generate_training_plan,
        generate_study_plan, build_calendar
    )

    constraint        = check_constraints(courses, db=db, user_id=user_id)
    study_plan        = generate_study_plan(courses, constraint, deadlines)
    training_sessions = generate_training_plan(
        sport      = user["sport"] or "general",
        load_level = constraint["load_level"],
    )
    calendar = build_calendar(study_plan, training_sessions, courses, include_training=True)

    cur.close()
    db.close()

    return {
        "user":       dict(user),
        "constraint": constraint,
        "calendar":   calendar,
    }

@app.post("/users")
def create_user(data: NewUser):
    import hashlib
    db = get_db()
    cur = db.cursor()

    # Check if email already exists
    cur.execute("SELECT user_id FROM users WHERE email = %s", (data.email,))
    if cur.fetchone():
        cur.close()
        db.close()
        raise HTTPException(status_code=400, detail="Email already registered.")

    # Hash password
    pw_hash = hashlib.sha256(data.password.encode()).hexdigest()

    cur.execute("""
        INSERT INTO users (name, email, password_hash, sport)
        VALUES (%s, %s, %s, %s)
        RETURNING user_id, name, sport
    """, (data.name, data.email, pw_hash, data.sport))

    user = cur.fetchone()
    db.commit()
    cur.close()
    db.close()

    return {"message": "User created", "user": user}


@app.post("/login")
def login(data: LoginRequest):
    import hashlib
    db = get_db()
    cur = db.cursor()

    pw_hash = hashlib.sha256(data.password.encode()).hexdigest()

    cur.execute("""
        SELECT user_id, name, sport FROM users
        WHERE email = %s AND password_hash = %s
    """, (data.email, pw_hash))

    user = cur.fetchone()
    cur.close()
    db.close()

    if not user:
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    return {"message": "Login successful", "user": user}


class UpdateSportRequest(BaseModel):
    sport: str

@app.patch("/users/{user_id}/sport")
def update_sport(user_id: int, data: UpdateSportRequest):
    db  = get_db()
    cur = db.cursor()
    cur.execute(
        "UPDATE users SET sport = %s WHERE user_id = %s",
        (data.sport, user_id)
    )
    db.commit()
    cur.close()
    db.close()
    return {"status": "updated"}


class AddDeadlineRequest(BaseModel):
    user_id:       int
    course_id:     int
    title:         str
    deadline_date: Optional[str] = None
    type:          str = "other"
    topics:        Optional[str] = None

@app.post("/deadlines/add")
def add_deadline(data: AddDeadlineRequest):
    db  = get_db()
    cur = db.cursor()

    deadline_date = None
    if data.deadline_date:
        try:
            from datetime import datetime
            deadline_date = datetime.strptime(data.deadline_date, "%Y-%m-%d").date()
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid date format.")

    # Ensure topics column exists
    try:
        cur.execute("""
            ALTER TABLE deadlines ADD COLUMN IF NOT EXISTS topics TEXT
        """)
        db.commit()
    except Exception:
        db.rollback()

    cur.execute("""
        INSERT INTO deadlines (user_id, course_id, title, deadline_date, type, topics)
        VALUES (%s, %s, %s, %s, %s, %s)
        RETURNING deadline_id
    """, (data.user_id, data.course_id, data.title, deadline_date, data.type, data.topics))

    deadline_id = cur.fetchone()["deadline_id"]
    db.commit()
    cur.close()
    db.close()

    return {"deadline_id": deadline_id, "status": "created"}


@app.post("/chat")
def chat(data: ChatRequest):
    db = get_db()
    cur = db.cursor()

    # Step 1 — fetch user profile
    cur.execute(
        "SELECT * FROM users WHERE user_id = %s",
        (data.user_id,)
    )
    user = cur.fetchone()

    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # Step 2 — fetch user courses and exam dates
    cur.execute(
        "SELECT course_id, course_name, exam_date, topics FROM courses WHERE user_id = %s",
        (data.user_id,)
    )
    courses = cur.fetchall()

    # Step 3 — fetch last 10 messages (conversation history)
    cur.execute("""
        SELECT role, content FROM messages
        WHERE user_id = %s
        ORDER BY created_at ASC
        LIMIT 3
    """, (data.user_id,))
    history = cur.fetchall()

    # Step 4 — save the user message to database
    cur.execute("""
        INSERT INTO messages (user_id, role, content)
        VALUES (%s, 'user', %s)
    """, (data.user_id, data.message))
    db.commit()

    # Step 5 — pass everything to the agent
    response = run_agent(
        user    = user,
        courses = courses,
        history = history,
        message = data.message,
        user_id = data.user_id,
        db      = db,
    )

    # Step 6 — save the agent response to database
    response_text = response["response"] if isinstance(response, dict) else response

    cur.execute("""
        INSERT INTO messages (user_id, role, content)
        VALUES (%s, 'assistant', %s)
    """, (data.user_id, response_text))
    db.commit()
    cur.close()
    db.close()

    return {
        "response": response["response"] if isinstance(response, dict) else response,
        "is_plan":  response.get("is_plan", False) if isinstance(response, dict) else False,
        "summary":  response.get("summary", None) if isinstance(response, dict) else None,
    }

@app.get("/history/{user_id}")
def get_history(user_id: int):
    db = get_db()
    cur = db.cursor()

    cur.execute("""
        SELECT role, content, created_at
        FROM messages
        WHERE user_id = %s
        ORDER BY created_at ASC
    """, (user_id,))

    messages = cur.fetchall()
    cur.close()
    db.close()

    return {"history": messages}

from pydantic import BaseModel
from typing import Optional

class EditEvent(BaseModel):
    iso_date:  str
    event_idx: int
    new_title: Optional[str] = None
    new_time:  Optional[str] = None
    action:    str  # "edit" or "delete"

@app.patch("/plan/event/{user_id}")
def edit_event(user_id: int, data: EditEvent):
    """
    Edits or deletes a calendar event.
    For now stores edits in a simple plan_edits table.
    """
    db  = get_db()
    cur = db.cursor()

    # Create edits table if not exists
    cur.execute("""
        CREATE TABLE IF NOT EXISTS plan_edits (
            id         SERIAL PRIMARY KEY,
            user_id    INTEGER NOT NULL,
            iso_date   TEXT NOT NULL,
            event_idx  INTEGER NOT NULL,
            action     TEXT NOT NULL,
            new_title  TEXT,
            new_time   TEXT,
            created_at TIMESTAMP DEFAULT NOW()
        )
    """)

    cur.execute("""
        INSERT INTO plan_edits
        (user_id, iso_date, event_idx, action, new_title, new_time)
        VALUES (%s, %s, %s, %s, %s, %s)
    """, (
        user_id, data.iso_date, data.event_idx,
        data.action, data.new_title, data.new_time,
    ))

    db.commit()
    cur.close()
    db.close()

    return {"status": "updated"}

class AddCourseRequest(BaseModel):
    user_id:     int
    course_code: str
    course_name: str
    exam_date:   Optional[str] = None  # ← make optional

class UpdateTopicsRequest(BaseModel):
    topics: str

@app.get("/courses/catalog")
def get_catalog():
    """Returns the full AUI course catalog grouped by department."""
    from agent import ALL_COURSES
    
    departments = {}
    for course in ALL_COURSES:
        dept = course.get("department", "Other")
        if dept not in departments:
            departments[dept] = []
        departments[dept].append({
            "code": course["code"],
            "name": course["name"],
        })
    
    return {"departments": departments}


@app.post("/courses/add")
def add_course(data: AddCourseRequest):
    """
    Adds a course to the student profile.
    Automatically generates topics using LLM.
    """
    from agent import generate_topics_for_course, match_course_catalog
    
    db  = get_db()
    cur = db.cursor()

    # Check if course already exists
    cur.execute("""
        SELECT course_id FROM courses
        WHERE user_id = %s AND LOWER(course_name) = LOWER(%s)
    """, (data.user_id, data.course_name))
    existing = cur.fetchone()

    if existing:
        cur.close()
        db.close()
        raise HTTPException(
            status_code=400,
            detail="This course is already in your profile."
        )

    # Parse exam date
    exam_date = None
    if data.exam_date:
        try:
            from datetime import datetime
            exam_date = datetime.strptime(data.exam_date, "%Y-%m-%d").date()
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail="Invalid date format. Use YYYY-MM-DD."
            )

    # Generate topics using LLM
    catalog_entry = match_course_catalog(data.course_name)
    topics_list   = generate_topics_for_course(
        data.course_name, catalog_entry
    )
    topics_str = ", ".join(topics_list)

    # Save to database
    cur.execute("""
        INSERT INTO courses (user_id, course_name, exam_date, topics)
        VALUES (%s, %s, %s, %s)
        RETURNING course_id
    """, (data.user_id, data.course_name, exam_date, topics_str))

    course_id = cur.fetchone()["course_id"]
    db.commit()
    cur.close()
    db.close()

    return {
        "course_id":   course_id,
        "course_name": data.course_name,
        "exam_date":   data.exam_date,
        "topics":      topics_list,
    }


@app.get("/courses/{user_id}")
def get_user_courses(user_id: int):
    """Returns all courses for a user."""
    db  = get_db()
    cur = db.cursor()

    cur.execute("""
        SELECT course_id, course_name, exam_date, topics
        FROM courses
        WHERE user_id = %s
        ORDER BY exam_date ASC
    """, (user_id,))

    courses = cur.fetchall()
    cur.close()
    db.close()

    result = []
    for c in courses:
        topics_list = []
        if c["topics"]:
            topics_list = [
                t.strip() for t in c["topics"].split(",")
                if t.strip()
            ]
        result.append({
            "course_id":   c["course_id"],
            "course_name": c["course_name"],
            "exam_date":   c["exam_date"].isoformat()
                           if c["exam_date"] else None,
            "topics":      topics_list,
        })

    return {"courses": result}


@app.patch("/courses/{course_id}/topics")
def update_topics(course_id: int, data: UpdateTopicsRequest):
    """Updates topics for a course."""
    db  = get_db()
    cur = db.cursor()

    cur.execute("""
        UPDATE courses SET topics = %s
        WHERE course_id = %s
    """, (data.topics, course_id))

    db.commit()
    cur.close()
    db.close()

    return {"status": "updated"}


@app.delete("/courses/{course_id}")
def delete_course(course_id: int):
    """Removes a course from the student profile."""
    db  = get_db()
    cur = db.cursor()

    cur.execute(
        "DELETE FROM courses WHERE course_id = %s",
        (course_id,)
    )

    db.commit()
    cur.close()
    db.close()

    return {"status": "deleted"}



@app.post("/plan/draft")
def draft_plan(data: DraftPlanRequest):
    from agent import (
        check_constraints, generate_training_plan,
        generate_study_plan, build_calendar,
        match_course_catalog, generate_topics_for_course,
    )
    from agent_reasoning import build_reasoning_narrative

    db  = get_db()
    cur = db.cursor()

    cur.execute("SELECT * FROM users WHERE user_id = %s",
                (data.user_id,))
    user = cur.fetchone()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    cur.execute(
        "SELECT course_id, course_name, exam_date, topics "
        "FROM courses WHERE user_id = %s ORDER BY exam_date ASC",
        (data.user_id,)
    )
    courses = cur.fetchall()

    # Auto-generate topics for courses missing them
    for course in courses:
        if not course["topics"]:
            catalog = match_course_catalog(course["course_name"])
            topics  = generate_topics_for_course(
                course["course_name"], catalog
            )
            cur.execute(
                "UPDATE courses SET topics = %s WHERE course_id = %s",
                (", ".join(topics), course["course_id"])
            )

    db.commit()

    # Reload with fresh topics
    cur.execute(
        "SELECT course_id, course_name, exam_date, topics "
        "FROM courses WHERE user_id = %s ORDER BY exam_date ASC",
        (data.user_id,)
    )
    courses = cur.fetchall()

    # Fetch deadlines
    from datetime import date as date_type
    cur.execute("""
        SELECT d.title, d.deadline_date, d.type, d.topics, d.course_id,
               c.course_name
        FROM deadlines d
        JOIN courses c ON d.course_id = c.course_id
        WHERE d.user_id = %s AND d.deadline_date >= %s
        ORDER BY d.deadline_date ASC
    """, (data.user_id, date_type.today()))
    deadlines = cur.fetchall()

    constraint        = check_constraints(courses, db=db, user_id=data.user_id)
    study_plan        = generate_study_plan(courses, constraint, deadlines)
    training_sessions = generate_training_plan(
        sport           = user["sport"] or "general",
        load_level      = constraint["load_level"],
        sessions_needed = 3,
    )
    calendar  = build_calendar(study_plan, training_sessions, courses)
    reasoning = build_reasoning_narrative(
        constraint        = constraint,
        study_plan        = study_plan,
        training_sessions = training_sessions,
        courses           = courses,
    )

    cur.close()
    db.close()

    return {
        "reasoning":  reasoning,
        "calendar":   calendar,
        "constraint": constraint,
        "draft": {
            "reasoning":         reasoning,
            "study_plan": [
                {
                    "course":     i["course"],
                    "exam_date":  i["exam_date"].isoformat()
                                  if i.get("exam_date") else None,
                    "days_until": i["days_until"],
                    "sessions":   i["sessions"],
                    "topics":     i["topics"],
                }
                for i in study_plan
            ],
            "training_sessions": [
                dict(w) for w in training_sessions
            ],
        },
    }


@app.post("/plan/confirm")
def confirm_plan(data: ConfirmPlanRequest):
    db  = get_db()
    cur = db.cursor()

    cur.execute(
        "INSERT INTO messages (user_id, role, content) "
        "VALUES (%s, 'assistant', %s)",
        (data.user_id, "Plan confirmed and applied to your calendar.")
    )
    db.commit()
    cur.close()
    db.close()

    return {"status": "confirmed", "calendar": data.calendar}


@app.post("/plan/negotiate")
def negotiate(data: NegotiateRequest):
    from agent_reasoning import negotiate_plan
    from agent import check_constraints

    db  = get_db()
    cur = db.cursor()

    cur.execute("SELECT * FROM users WHERE user_id = %s",
                (data.user_id,))
    user = cur.fetchone()

    cur.execute(
        "SELECT course_id, course_name, exam_date, topics "
        "FROM courses WHERE user_id = %s",
        (data.user_id,)
    )
    courses    = cur.fetchall()
    constraint = check_constraints(courses)

    cur.execute(
        "INSERT INTO messages (user_id, role, content) "
        "VALUES (%s, 'user', %s)",
        (data.user_id, data.message)
    )
    db.commit()
    cur.close()
    db.close()

    result = negotiate_plan(
        user         = user,
        current_plan = data.draft,
        reasoning    = data.draft.get("reasoning", {}),
        message      = data.message,
        constraint   = constraint,
        courses      = courses,
    )

    return result