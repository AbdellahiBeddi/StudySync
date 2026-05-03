# agent.py

import requests
import re
import json
import os
from datetime import date, timedelta
from typing import Dict, List
# ---------------------------------------------------------------------------
# Load datasets
# ---------------------------------------------------------------------------

_BASE_DIR      = os.path.dirname(__file__)
_WORKOUTS_PATH = os.path.join(_BASE_DIR, "workouts.json")
_COURSES_PATH  = os.path.join(_BASE_DIR, "courses.json")

try:
    with open(_WORKOUTS_PATH, "r", encoding="utf-8") as f:
        ALL_WORKOUTS = json.load(f)
    print(f"[Agent] Loaded {len(ALL_WORKOUTS)} workouts.")
except Exception as e:
    print(f"[Agent] Could not load workouts.json: {e}")
    ALL_WORKOUTS = []

try:
    with open(_COURSES_PATH, "r", encoding="utf-8") as f:
        ALL_COURSES = json.load(f)
    print(f"[Agent] Loaded {len(ALL_COURSES)} AUI courses.")
except Exception as e:
    print(f"[Agent] Could not load courses.json: {e}")
    ALL_COURSES = []


# ---------------------------------------------------------------------------
# Course catalog matcher
# ---------------------------------------------------------------------------

def match_course_catalog(course_name):
    name_lower = course_name.lower().strip()
    for course in ALL_COURSES:
        if course["name"].lower() == name_lower:
            return course
    for course in ALL_COURSES:
        if name_lower in course["name"].lower():
            return course
    for course in ALL_COURSES:
        if course["name"].lower() in name_lower:
            return course
    words = name_lower.split()
    for course in ALL_COURSES:
        course_words = course["name"].lower().split()
        matches = sum(1 for w in words if w in course_words)
        if matches >= 2:
            return course
    return None


# ---------------------------------------------------------------------------
# LLM — extract all possible topics for a course
# Called immediately when a course is added via the form
# ---------------------------------------------------------------------------

def generate_topics_for_course(course_name, catalog_entry=None):
    """
    Calls the LLM to extract all possible exam topics for a course.
    This is the key LLM call for academic intelligence.
    Returns a list of topic strings.
    """

    context = ""
    if catalog_entry and catalog_entry.get("typical_topics"):
        context = (
            f"The AUI catalog lists these as base topics: "
            f"{', '.join(catalog_entry['typical_topics'])}. "
            f"Use these and expand with all other relevant topics."
        )

    system_prompt = """You are a university academic expert.
When given a course name, extract ALL possible exam topics for that course.
Cover every major concept a student could be tested on.
Return ONLY a JSON array of topic strings.
No extra text. No markdown. No explanation. Just the JSON array.
Example: ["Linear Regression", "Gradient Descent", "Neural Networks", "SVM"]"""

    user_prompt = (
        f"Extract all possible exam topics for: {course_name}. "
        f"{context}"
        f"Return ONLY a JSON array."
    )

    try:
        response = requests.post(
            "http://localhost:11434/api/chat",
            json={
                "model":  "mistral",
                "stream": False,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_prompt},
                ],
            },
            timeout=120,
        )
        raw = response.json()["message"]["content"].strip()

        # Strip markdown fences
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[-1]
            raw = raw.rsplit("```", 1)[0]

        # Find JSON array
        start = raw.find("[")
        end   = raw.rfind("]")
        if start >= 0 and end >= 0:
            raw = raw[start:end + 1]

        topics = json.loads(raw)
        if isinstance(topics, list):
            return [str(t).strip() for t in topics if t]

    except Exception as e:
        print(f"[Agent] Topic generation failed: {e}")

    # Fallback to catalog topics
    if catalog_entry and catalog_entry.get("typical_topics"):
        return catalog_entry["typical_topics"]

    return ["Review all material"]


# ---------------------------------------------------------------------------
# Intent detection — 3 intents only
# Courses added via form so no course-related intents needed
# ---------------------------------------------------------------------------

def detect_intent(message):
    """
    3 intents:
        generate_plan → student wants their weekly plan
        help_me       → student wants explanation or tutoring
        ask_question  → general question or conversation
    """
    msg = message.lower().strip()

    plan_triggers = [
        "generate my plan", "make a plan",
        "create a plan",    "my plan",
        "what is my plan",  "give me a plan",
        "build my plan",    "plan for this week",
        "show my plan",     "generate plan",
        "get my plan",      "create my plan",
        "plan my week",
    ]
    for trigger in plan_triggers:
        if trigger in msg:
            return "generate_plan"

    help_triggers = [
        "explain",             "what is",
        "how does",            "tell me about",
        "help me",             "help me study",
        "quiz me",             "practice questions",
        "summarize",           "what are",
        "how do i",            "teach me",
        "i don't understand",  "i dont understand",
        "what does",           "describe",
        "give me an example",  "example of",
        "warmup for",          "how to do",
        "workout details",     "tell me more",
        "can you explain",     "could you explain",
        "break it down",       "walk me through",
    ]
    for trigger in help_triggers:
        if trigger in msg:
            return "help_me"

    return "ask_question"


# ---------------------------------------------------------------------------
# Constraint engine — pure logic, no LLM
# ---------------------------------------------------------------------------

def check_constraints(courses, db=None, user_id=None) -> Dict:
    """
    Assesses academic load from both courses and deadlines tables.
 
    Priority:
      - Exams (from courses.exam_date) — highest weight
      - Projects/Cases (from deadlines) — medium weight  
      - Quizzes (from deadlines) — lower weight
 
    Returns load_level, urgent_exam, days_until, and all_deadlines.
    """
 
    today    = date.today()
    min_days = None
    urgent   = None
    all_events = []
 
    # ── Read from courses table (exam dates) ─────────────────────────────
    for course in (courses or []):
        exam_date = course.get("exam_date")
        if not exam_date:
            continue
        days = (exam_date - today).days
        if days < 0:
            continue
        all_events.append({
            "title":  f"{course['course_name']} Exam",
            "days":   days,
            "type":   "exam",
            "weight": 3,  # highest weight
        })
 
    # ── Read from deadlines table ─────────────────────────────────────────
    if db and user_id:
        try:
            cur = db.cursor()
            cur.execute("""
                SELECT d.title, d.deadline_date, d.type, d.topics, c.course_name
                FROM deadlines d
                JOIN courses c ON d.course_id = c.course_id
                WHERE d.user_id = %s
                AND d.deadline_date >= %s
                ORDER BY d.deadline_date ASC
            """, (user_id, today))
            rows = cur.fetchall()
            cur.close()
 
            for row in rows:
                if not row["deadline_date"]:
                    continue
                days = (row["deadline_date"] - today).days
                if days < 0:
                    continue
 
                weight = {
                    "exam":     3,
                    "project":  2,
                    "case":     2,
                    "quiz":     1,
                    "homework": 1,
                    "other":    1,
                }.get(row["type"], 1)
 
                all_events.append({
                    "title":  f"{row['course_name']} — {row['title']}",
                    "days":   days,
                    "type":   row["type"],
                    "weight": weight,
                })
        except Exception as e:
            print(f"[Constraints] Could not read deadlines: {e}")
 
    # ── Find most urgent weighted event ──────────────────────────────────
    if not all_events:
        return {
            "load_level":    "normal",
            "urgent_exam":   None,
            "days_until":    None,
            "all_deadlines": [],
        }
 
    # Sort by urgency score: closer + higher weight = more urgent
    def urgency(event):
        days   = event["days"]
        weight = event["weight"]
        if days == 0: return 1000 * weight
        return (weight * 10) / days
 
    all_events.sort(key=urgency, reverse=True)
    most_urgent = all_events[0]
    min_days    = most_urgent["days"]
    urgent      = most_urgent["title"]
 
    # ── Calculate load level ──────────────────────────────────────────────
    # Adjust thresholds based on event weight
    if most_urgent["weight"] == 3:  # exam
        if min_days <= 2:   load_level = "high"
        elif min_days <= 5: load_level = "moderate"
        else:               load_level = "normal"
    elif most_urgent["weight"] == 2:  # project/case
        if min_days <= 1:   load_level = "high"
        elif min_days <= 3: load_level = "moderate"
        else:               load_level = "normal"
    else:  # quiz/homework
        if min_days == 0:   load_level = "moderate"
        else:               load_level = "normal"
 
    return {
        "load_level":    load_level,
        "urgent_exam":   urgent,
        "days_until":    min_days,
        "all_deadlines": all_events[:5],  # top 5 most urgent
    }

# ---------------------------------------------------------------------------
# Training plan generator
# ---------------------------------------------------------------------------

def generate_training_plan(sport, load_level, sessions_needed=3):
    sport   = sport.lower().strip()
    allowed = {
        "high":     ["low"],
        "moderate": ["low", "medium"],
        "normal":   ["low", "medium", "high"],
    }.get(load_level, ["low", "medium", "high"])

    filtered = [
        w for w in ALL_WORKOUTS
        if w.get("sport", "").lower() == sport
        and w.get("intensity", "medium").lower() in allowed
    ]

    if not filtered:
        filtered = [
            w for w in ALL_WORKOUTS
            if w.get("sport", "").lower() in ["universal", "general", ""]
            and w.get("intensity", "medium").lower() in allowed
        ]

    if not filtered:
        filtered = ALL_WORKOUTS[:sessions_needed]

    return filtered[:sessions_needed]


# ---------------------------------------------------------------------------
# Study plan generator — one session per topic
# ---------------------------------------------------------------------------

def generate_study_plan(courses, constraint, deadlines=None):
    """
    Generates study sessions based on deadlines the student added.
    
    Key principle: only creates sessions for topics the student
    explicitly kept in their course card. If a student has 2 topics,
    they get 2 study sessions — not the full syllabus.
    
    Each deadline type gets appropriate study preparation:
    - Exam: topic sessions + review + practice
    - Quiz: focused review only
    - Project/Case: work sessions
    - Assignment/Homework: single work session
    """
    today      = date.today()
    study_plan = []
    processed_courses = set()

    # ── Build from deadlines table ────────────────────────────────────
    if deadlines:
        # Group deadlines by course
        by_course = {}
        for d in deadlines:
            cname = d.get("course_name", "Unknown")
            if cname not in by_course:
                by_course[cname] = {
                    "deadlines": [],
                    "course_id": d.get("course_id"),
                }
            by_course[cname]["deadlines"].append(d)

        for cname, info in by_course.items():
            # Find topics for this course
            topics_raw = ""
            for c in (courses or []):
                if c["course_name"] == cname:
                    topics_raw = c.get("topics", "")
                    break

            topic_list = (
                [t.strip() for t in topics_raw.split(",") if t.strip()]
                if topics_raw else []
            )

            # Process each deadline individually
            for d in info["deadlines"]:
                dd = d.get("deadline_date")
                if not dd:
                    continue
                if isinstance(dd, str):
                    try:
                        dd = date.fromisoformat(dd)
                    except ValueError:
                        continue
                days_until = (dd - today).days
                if days_until < 0:
                    continue

                dtype = d.get("type", "other")
                dtitle = d.get("title", "Deadline")
                sessions = []

                # Use deadline-specific topics if set,
                # otherwise fall back to course topics
                deadline_topics_raw = d.get("topics", "")
                if deadline_topics_raw:
                    deadline_topics = [
                        t.strip() for t in deadline_topics_raw.split(",")
                        if t.strip()
                    ]
                else:
                    deadline_topics = topic_list

                if dtype == "exam":
                    # Exam: one session per selected topic + review + practice
                    for topic in deadline_topics:
                        sessions.append({
                            "type":     "study",
                            "title":    topic,
                            "duration": "1.5 hours",
                            "category": "topic",
                        })
                    if not topic_list:
                        sessions.append({
                            "type":     "study",
                            "title":    f"Study for {dtitle}",
                            "duration": "2 hours",
                            "category": "topic",
                        })
                    if days_until > 2:
                        sessions.append({
                            "type":     "study",
                            "title":    f"Review — {dtitle}",
                            "duration": "2 hours",
                            "category": "review",
                        })
                    if days_until > 3:
                        sessions.append({
                            "type":     "study",
                            "title":    f"Practice — {dtitle}",
                            "duration": "1 hour",
                            "category": "practice",
                        })

                elif dtype == "quiz":
                    # Quiz: focused review, no per-topic breakdown
                    sessions.append({
                        "type":     "study",
                        "title":    f"Review for {dtitle}",
                        "duration": "1 hour",
                        "category": "review",
                    })

                elif dtype in ("project", "case"):
                    # Project/Case: work sessions spread out
                    sessions.append({
                        "type":     "study",
                        "title":    f"Work on {dtitle}",
                        "duration": "2 hours",
                        "category": "topic",
                    })
                    if days_until > 2:
                        sessions.append({
                            "type":     "study",
                            "title":    f"Finalize {dtitle}",
                            "duration": "1.5 hours",
                            "category": "review",
                        })

                else:
                    # Homework/Assignment/Other: single session
                    sessions.append({
                        "type":     "study",
                        "title":    f"Complete {dtitle}",
                        "duration": "1.5 hours",
                        "category": "topic",
                    })

                if sessions:
                    study_plan.append({
                        "course":     cname,
                        "exam_date":  dd,
                        "days_until": days_until,
                        "sessions":   sessions,
                        "topics":     topic_list,
                    })

            processed_courses.add(cname)

    # ── Fallback: courses with exam_date but no deadlines ─────────────
    for course in (courses or []):
        if course["course_name"] in processed_courses:
            continue

        exam_date = course.get("exam_date")
        if not exam_date:
            continue

        days_until = (exam_date - today).days
        if days_until < 0:
            continue

        topics_raw = course.get("topics", "")
        topic_list = (
            [t.strip() for t in topics_raw.split(",") if t.strip()]
            if topics_raw else []
        )

        sessions = []
        for topic in topic_list:
            sessions.append({
                "type":     "study",
                "title":    topic,
                "duration": "1.5 hours",
                "category": "topic",
            })

        if not topic_list:
            sessions.append({
                "type":     "study",
                "title":    "Study for exam",
                "duration": "2 hours",
                "category": "topic",
            })

        if days_until > 2:
            sessions.append({
                "type":     "study",
                "title":    "Full review",
                "duration": "2 hours",
                "category": "review",
            })

        if days_until > 3:
            sessions.append({
                "type":     "study",
                "title":    "Practice questions",
                "duration": "1 hour",
                "category": "practice",
            })

        study_plan.append({
            "course":     course["course_name"],
            "exam_date":  exam_date,
            "days_until": days_until,
            "sessions":   sessions,
            "topics":     topic_list,
        })

    study_plan.sort(key=lambda x: x["days_until"])
    return study_plan


# ---------------------------------------------------------------------------
# Calendar builder
# ---------------------------------------------------------------------------

def build_calendar(study_plan, training_sessions, courses, include_training=True):
    """
    Builds a 7-day calendar grid.
    
    Training is only included when include_training=True,
    which happens only during explicit plan generation.
    Passive calendar loads (page refresh) only show study + exams.
    """
    today      = date.today()
    calendar   = []

    # Collect exam dates from deadlines in study_plan
    exam_dates = {}
    for course in courses:
        ed = course.get("exam_date")
        if ed:
            exam_dates[ed] = course["course_name"]

    # Also mark exam-type deadlines from study_plan
    for item in study_plan:
        if any(s.get("category") == "topic" for s in item["sessions"]):
            ed = item["exam_date"]
            if ed and ed not in exam_dates:
                exam_dates[ed] = item["course"]

    # Flatten study sessions with day assignments
    all_study = []
    for item in study_plan:
        exam_d    = item["exam_date"]
        days_left = (exam_d - today).days
        sessions  = item["sessions"]
        n         = len(sessions)

        for idx, session in enumerate(sessions):
            day_offset = (
                int((idx / n) * max(days_left - 1, 1))
                if n > 1 else max(days_left - 2, 0)
            )
            if day_offset >= days_left:
                day_offset = max(days_left - 1, 0)
            # Keep within 7-day window
            if day_offset > 6:
                day_offset = 6

            all_study.append({
                "date":     today + timedelta(days=day_offset),
                "type":     "study",
                "title":    f"{item['course']} — {session['title']}",
                "duration": session["duration"],
                "editable": True,
            })

    # Training — only when explicitly requested
    training_assigned = []
    if include_training and training_sessions:
        study_days = {s["date"] for s in all_study}
        t_idx = 0

        for i in range(7):
            current = today + timedelta(days=i)
            if (current not in exam_dates
                    and current not in study_days
                    and t_idx < len(training_sessions)):
                w = training_sessions[t_idx]
                training_assigned.append({
                    "date":      current,
                    "type":      "training",
                    "title":     w.get("workout_name", w.get("name", "Workout")),
                    "duration":  f"{w.get('duration_min', 30)} min",
                    "intensity": w.get("intensity", "medium"),
                    "editable":  True,
                })
                t_idx += 1

    # Build 7-day grid
    for i in range(7):
        current_date = today + timedelta(days=i)
        is_exam      = current_date in exam_dates
        events       = []

        if is_exam:
            events.append({
                "type":     "exam",
                "title":    f"{exam_dates[current_date]} — EXAM",
                "duration": "Good luck!",
                "editable": False,
            })

        for s in all_study:
            if s["date"] == current_date:
                events.append(s)
        for t in training_assigned:
            if t["date"] == current_date:
                events.append(t)

        calendar.append({
            "day":      current_date.strftime("%A"),
            "date":     current_date.strftime("%B %d"),
            "iso_date": current_date.isoformat(),
            "is_exam":  is_exam,
            "is_today": i == 0,
            "events":   events,
        })

    return calendar


# ---------------------------------------------------------------------------
# Build student context string
# Injected into every LLM system prompt
# ---------------------------------------------------------------------------

def build_context(user, courses, constraint):
    ctx = (
        f"Student: {user['name']}\n"
        f"Sport: {user.get('sport', 'general')}\n"
        f"Academic load: {constraint['load_level'].upper()}"
    )

    if constraint["urgent_exam"]:
        ctx += (
            f"\nUrgent exam: {constraint['urgent_exam']} "
            f"in {constraint['days_until']} day(s)"
        )

    if courses:
        names = [c["course_name"] for c in courses]
        ctx  += f"\nCourses: {', '.join(names)}"

    return ctx


# ---------------------------------------------------------------------------
# System prompts for each mode
# ---------------------------------------------------------------------------

def build_planner_prompt(user, courses, constraint):
    context = build_context(user, courses, constraint)
    return f"""You are StudySync — smart planner and coach
for Al Akhawayn University students.

{context}

A weekly plan has just been generated for this student.
Your job is to:
1. Confirm the plan is ready in a warm encouraging way
2. Briefly mention what you can help with:
   - Explain any study topic in detail
   - Generate practice questions or quizzes
   - Explain any training workout with technique tips
3. Keep it short and motivating

Never use markdown like ** or #.
Respond in English only."""


def build_tutor_prompt(user, courses, constraint):
    context = build_context(user, courses, constraint)
    return f"""You are StudySync acting as a personal tutor
for {user['name']} at Al Akhawayn University.

{context}

Your role:
- Give detailed thorough explanations with real examples
- Break down complex topics step by step
- Use analogies when helpful
- Generate practice questions when asked
- Explain training workouts with technique and tips
- Keep the conversation going — invite follow-up questions
- Be encouraging and patient

Never use markdown like ** or #.
Respond in English only.
Be detailed — this is a tutoring session, not a quick answer."""


def build_general_prompt(user, courses, constraint):
    context = build_context(user, courses, constraint)
    return f"""You are StudySync for Al Akhawayn University.

{context}

Answer helpfully and concisely — under 80 words.
Be warm and encouraging.
Never use markdown like ** or #.
Respond in English only."""


# ---------------------------------------------------------------------------
# LLM call — sends full conversation history for memory
# ---------------------------------------------------------------------------

def call_ollama(system_prompt, history, new_message):
    """
    Sends the full conversation history to Ollama.
    This gives the LLM memory of previous messages
    so students can have multi-turn tutoring conversations.
    """
    messages = [
        {"role": m["role"], "content": m["content"]}
        for m in history
    ]
    messages.append({"role": "user", "content": new_message})

    response = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model":  "mistral",
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt}
            ] + messages,
        },
        timeout=300,
    )
    return response.json()["message"]["content"]


# ---------------------------------------------------------------------------
# Main orchestrator — 3 modes
# ---------------------------------------------------------------------------

def run_agent(user, courses, history, message, user_id, db):
    """
    3-mode orchestrator:

    Mode 1 — generate_plan:
        Reads courses from DB
        Auto-generates topics for courses missing them
        Runs constraint engine
        Builds study + training plan
        LLM offers help after

    Mode 2 — help_me (tutor):
        Full LLM conversation with history
        Detailed explanations, examples, practice questions
        Student can keep asking follow-up questions

    Mode 3 — ask_question (general):
        Short LLM answer
        Aware of student profile and load level
    """

    print(f"\n[Agent] Message: {message}")

    intent     = detect_intent(message)
    constraint = check_constraints(courses, db=db, user_id=user_id)

    print(f"[Agent] Intent:     {intent}")
    print(f"[Agent] Load level: {constraint['load_level']}")

    # ── Mode 1: Generate plan ─────────────────────────────────────────────
    if intent == "generate_plan":

        # Auto-generate topics for any course missing them
        cur = db.cursor()
        for course in courses:
            if not course.get("topics"):
                print(f"[Agent] Generating topics for "
                      f"{course['course_name']}...")
                catalog = match_course_catalog(course["course_name"])
                topics  = generate_topics_for_course(
                    course["course_name"], catalog
                )
                cur.execute("""
                    UPDATE courses SET topics = %s
                    WHERE course_id = %s
                """, (", ".join(topics), course["course_id"]))
                print(f"[Agent] Topics saved: {topics}")

        db.commit()

        # Reload courses with fresh topics
        cur.execute("""
            SELECT course_name, exam_date, topics, course_id
            FROM courses WHERE user_id = %s
        """, (user_id,))
        courses = cur.fetchall()

        # Fetch deadlines for study plan
        cur.execute("""
            SELECT d.title, d.deadline_date, d.type, d.topics, d.course_id,
                   c.course_name
            FROM deadlines d
            JOIN courses c ON d.course_id = c.course_id
            WHERE d.user_id = %s AND d.deadline_date >= %s
            ORDER BY d.deadline_date ASC
        """, (user_id, date.today()))
        deadlines = cur.fetchall()
        cur.close()

        # Rebuild everything with fresh data
        constraint        = check_constraints(courses, db=db, user_id=user_id)
        study_plan        = generate_study_plan(courses, constraint, deadlines)
        training_sessions = generate_training_plan(
            sport           = user["sport"] or "general",
            load_level      = constraint["load_level"],
            sessions_needed = 3,
        )

        # Build summary
        study_count    = sum(len(i["sessions"]) for i in study_plan)
        training_count = len(training_sessions)
        load_note = {
            "high":     "Exam very soon — training is light.",
            "moderate": "Exam coming — balanced plan.",
            "normal":   "Normal week — full training.",
        }.get(constraint["load_level"], "")

        summary = (
            f"I created {study_count} study session(s) and "
            f"{training_count} training session(s). {load_note}"
        )

        # LLM confirms plan and offers help
        system_prompt = build_planner_prompt(user, courses, constraint)
        llm_response  = call_ollama(
            system_prompt,
            [],
            (
                f"Plan summary: {summary}. "
                f"Tell the student the plan is ready and offer "
                f"to help them study topics or understand workouts."
            ),
        )

        print(f"[Agent] Plan generated. "
              f"Study: {study_count}, Training: {training_count}")

        return {
            "response": llm_response,
            "is_plan":  True,
            "summary":  summary,
        }

    # ── Mode 2: Tutor mode ────────────────────────────────────────────────
    if intent == "help_me":
        system_prompt = build_tutor_prompt(user, courses, constraint)
        response      = call_ollama(system_prompt, history, message)
        print(f"[Agent] Tutor: {response[:80]}...")
        return {
            "response": response,
            "is_plan":  False,
            "summary":  None,
        }

    # ── Mode 3: General question ──────────────────────────────────────────
    system_prompt = build_general_prompt(user, courses, constraint)
    response      = call_ollama(system_prompt, history, message)
    print(f"[Agent] General: {response[:80]}...")
    return {
        "response": response,
        "is_plan":  False,
        "summary":  None,
    }