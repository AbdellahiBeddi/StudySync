"""
agent/syllabus_parser.py

AUI Semantic Ingestor — parses syllabus PDFs and extracts:
  - Course code and name
  - All deadlines (exams, quizzes, projects, cases)
  - Topics from course description and schedule

Flow:
  1. pdfplumber extracts text from PDF (first 4 pages)
  2. Regex + pattern matching extracts structured data (NO LLM)
  3. Saved to courses + deadlines tables automatically

Why no LLM?
  - Regex extraction is instant (<1 second vs 30-60 seconds)
  - AUI syllabi follow predictable formats
  - Course codes, dates, and deadline keywords are easy to match
  - LLM fallback kept as optional backup
"""

import re
import json
import requests
import pdfplumber
from datetime import date, datetime
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# Extract text from PDF
# ---------------------------------------------------------------------------

def extract_pdf_text(pdf_path: str, max_pages: int = 4) -> str:
    """
    Extracts text from the first N pages of a PDF.
    First 4 pages contain course info, schedule, and deadlines.
    """
    text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            pages = pdf.pages[:max_pages]
            for i, page in enumerate(pages):
                page_text = page.extract_text()
                if page_text:
                    text += f"\n--- PAGE {i+1} ---\n{page_text}"
    except Exception as e:
        print(f"[Ingestor] PDF extraction error: {e}")
        return ""

    print(f"[Ingestor] Extracted {len(text)} characters from PDF")
    return text


# ---------------------------------------------------------------------------
# Regex-based extraction — FAST, no LLM needed
# ---------------------------------------------------------------------------

def extract_course_code(text: str) -> str:
    """
    Finds AUI course codes. Analyzed from 9 real AUI syllabi:
    
    ACC 2301: with space       | CSC3331: no space
    FIN3301: no space          | (SP26-CSC337402): semester prefix
    CSC-3315 03: with dash     | CSC 3324-03&04: with sections
    MTH 2301: with space       | MGT 3301: with space
    MKT 3301-02: with section
    
    Searches first 30 lines, skips prerequisite lines.
    """
    lines = text.split('\n')[:30]
    skip_words = ['prerequisit', 'required', 'prior', 'corequisit']
    
    # Priority 1: Semester prefix — (SP26-CSC337402)
    for line in lines:
        match = re.search(
            r'(?:SP|FA|SU)\d{2}[- ]?([A-Z]{2,4})[- ]?(\d{4})',
            line
        )
        if match:
            return f"{match.group(1)} {match.group(2)}"
    
    # Priority 2: "Course no/code" label — CSC-3315
    for line in lines:
        match = re.search(
            r'(?:course\s*(?:no|code|number))\s*[: ]\s*([A-Z]{2,4})[- ]?(\d{4})',
            line, re.IGNORECASE
        )
        if match:
            return f"{match.group(1).upper()} {match.group(2)}"
    
    # Priority 3: CODE with space on non-prerequisite lines
    for line in lines:
        if any(w in line.lower() for w in skip_words):
            continue
        match = re.search(r'\b([A-Z]{2,4})\s+(\d{4})\b', line)
        if match:
            return f"{match.group(1)} {match.group(2)}"
    
    # Priority 4: CODE without space on non-prerequisite lines
    for line in lines:
        if any(w in line.lower() for w in skip_words):
            continue
        match = re.search(r'\b([A-Z]{2,4})(\d{4})\b', line)
        if match:
            return f"{match.group(1)} {match.group(2)}"

    return ""


def extract_course_name(text: str, course_code: str) -> str:
    """
    Finds the course name from AUI syllabi patterns:
    - "Course Title  Principles of Marketing" (table label)
    - "FIN3301: Principles of Finance" (code: name)
    - "ACC 2301: Accounting Principle I" (code: name) 
    - "Advanced Distributed Programming Paradigms Course" (standalone title)
    """
    if not course_code:
        return "Unknown Course"

    escaped = re.escape(course_code)
    escaped_nospace = course_code.replace(" ", r"\s*")

    # Priority 1: "Course Title" label in a table
    match = re.search(
        r'[Cc]ourse\s*[Tt]itle\s+(.+?)(?:\s{2,}|\t|[Pp]re)',
        text
    )
    if match:
        name = match.group(1).strip().split('\n')[0].strip()
        name = re.sub(r'\s*(Fall|Spring|Summer|Semester|Section|Credit).*',
                       '', name, flags=re.IGNORECASE)
        if len(name) > 5 and len(name) < 80:
            return name

    # Priority 2: CODE: Name or CODE - Name
    match = re.search(
        rf'{escaped_nospace}\s*[:\-\u2013\u2014]\s*(.+?)(?:\n|$)',
        text
    )
    if match:
        name = match.group(1).strip().split('\n')[0].strip()
        # Clean up section numbers and schedule info
        name = re.sub(r'\s*[-–]\s*\d+\s*&?\s*\d*\s*[-–].*', '', name)
        name = re.sub(r'\s*(Section|TR|MW|MWF|DR\.).*', '', name, flags=re.I)
        name = re.sub(r'\s*\(.*', '', name)
        if len(name) > 5 and len(name) < 80:
            return name

    # Priority 3: "Title :" label (CSC3315 style)
    match = re.search(r'[Tt]itle\s*:\s*(.+?)(?:\s{2,}|\t|\n|Room)', text)
    if match:
        name = match.group(1).strip()
        if len(name) > 3 and len(name) < 80:
            return name

    # Priority 4: line before or after the course code
    lines = text.split('\n')
    for i, line in enumerate(lines[:20]):
        if re.search(escaped_nospace, line):
            # Check next line
            if i + 1 < len(lines):
                next_line = lines[i + 1].strip()
                if (len(next_line) > 5 and len(next_line) < 80
                        and not re.match(r'^(Syllabus|Semester|Spring|Fall|Section|Credit)', next_line, re.I)):
                    return next_line
            # Check previous line
            if i > 0:
                prev_line = lines[i - 1].strip()
                if (len(prev_line) > 5 and len(prev_line) < 80
                        and not re.match(r'^(School|Al Akhawayn|University)', prev_line, re.I)):
                    return prev_line
            break

    return course_code


def extract_dates(text: str) -> List[Dict]:
    """
    Finds all dates in the text using multiple formats.
    Returns list of {original, parsed_date, context} dicts.
    """
    dates_found = []

    months = (
        r'(?:January|February|March|April|May|June|'
        r'July|August|September|October|November|December)'
    )
    month_abbr = (
        r'(?:Jan|Feb|Mar|Apr|May|Jun|'
        r'Jul|Aug|Sep|Oct|Nov|Dec)'
    )

    patterns = [
        # March 15, 2026 or March 15 2026
        (rf'({months})\s+(\d{{1,2}})\s*,?\s*(\d{{4}})',
         '%B %d %Y'),
        # Mar 15, 2026
        (rf'({month_abbr})\.?\s+(\d{{1,2}})\s*,?\s*(\d{{4}})',
         '%b %d %Y'),
        # 15 March 2026
        (rf'(\d{{1,2}})\s+({months})\s+(\d{{4}})',
         '%d %B %Y'),
        # MM/DD/YYYY
        (r'(\d{1,2})/(\d{1,2})/(\d{4})',
         'MDY'),
        # MM/DD/YY — AUI uses this: 10/22/24 (CSC3331)
        (r'(\d{1,2})/(\d{1,2})/(\d{2})\b',
         'MDY_SHORT'),
        # YYYY-MM-DD
        (r'(\d{4})-(\d{2})-(\d{2})',
         'ISO'),
        # D - Mon or DD - Mon — FIN3301 uses: "4 - Feb"
        (rf'(\d{{1,2}})\s*[-–]\s*({month_abbr})',
         'D_MON'),
        # Mon-DD — MKT3301 uses: "Feb-12", "Mar-03"
        (rf'({month_abbr})[- ](\d{{1,2}})',
         'MON_D'),
    ]

    for pattern, fmt in patterns:
        for match in re.finditer(pattern, text):
            try:
                raw = match.group(0)
                start = max(0, match.start() - 60)
                end   = min(len(text), match.end() + 40)
                context = text[start:end].replace('\n', ' ').strip()

                if fmt == 'MDY':
                    m, d, y = match.groups()
                    parsed = datetime(int(y), int(m), int(d)).date()
                elif fmt == 'MDY_SHORT':
                    m, d, y = match.groups()
                    year = int(y)
                    year = year + 2000 if year < 100 else year
                    parsed = datetime(year, int(m), int(d)).date()
                elif fmt == 'ISO':
                    y, m, d = match.groups()
                    parsed = datetime(int(y), int(m), int(d)).date()
                elif fmt == 'D_MON':
                    d_str, mon_str = match.groups()
                    tmp = datetime.strptime(f"{d_str} {mon_str}", "%d %b")
                    now = date.today()
                    parsed = tmp.replace(year=now.year).date()
                    if parsed.month < now.month - 1:
                        parsed = parsed.replace(year=now.year + 1)
                elif fmt == 'MON_D':
                    mon_str, d_str = match.groups()
                    tmp = datetime.strptime(f"{d_str} {mon_str}", "%d %b")
                    now = date.today()
                    parsed = tmp.replace(year=now.year).date()
                    if parsed.month < now.month - 1:
                        parsed = parsed.replace(year=now.year + 1)
                else:
                    clean = re.sub(r'[,.]', '', raw).strip()
                    parsed = datetime.strptime(clean, fmt).date()
                    if parsed.year < 2000:
                        parsed = parsed.replace(year=date.today().year)

                dates_found.append({
                    "original": raw,
                    "date":     parsed,
                    "context":  context,
                })

            except (ValueError, IndexError):
                continue

    return dates_found


def classify_deadline(context: str) -> tuple:
    """
    Classifies a deadline based on surrounding text context.
    Returns (title, type) tuple.
    """
    ctx = context.lower()

    type_patterns = {
        "exam": [
            r'final\s*exam', r'midterm\s*exam', r'midterm',
            r'final', r'exam\s*\d', r'exam',
        ],
        "quiz": [
            r'quiz\s*\d', r'quiz', r'quizzes',
        ],
        "project": [
            r'project\s*\d', r'final\s*project', r'project',
            r'term\s*paper', r'research\s*paper', r'paper',
            r'presentation',
        ],
        "case": [
            r'case\s*study', r'case\s*\d', r'case\s*analysis',
            r'case\s*report', r'case',
        ],
        "homework": [
            r'homework\s*\d', r'assignment\s*\d', r'hw\s*\d',
            r'homework', r'assignment', r'problem\s*set',
        ],
    }

    for deadline_type, patterns in type_patterns.items():
        for pattern in patterns:
            match = re.search(pattern, ctx)
            if match:
                title = match.group(0).strip().title()
                return (title, deadline_type)

    if any(w in ctx for w in ['due', 'submit', 'deadline', 'graded']):
        words = context.split()
        title = ' '.join(words[:4]).strip().title()
        return (title, "other")

    return (None, None)


def extract_topics_from_text(text: str) -> List[str]:
    """
    Extracts topics from AUI syllabi. Analyzed patterns:
    
    ACC2301: Bullet list under "Course Resources"
    CSC3331: "Topic" column in weekly schedule table
    FIN3301: "Topics to be covered" section with chapter list
    CSC3374: "Part 1 - Part 5" in course description
    CSC3315: "Topical Outline" section with descriptions
    CSC3324: "TOPICAL OUTLINE" week/topics table
    MTH2301: "Sections/Topics" table
    MGT3301: "Topics #" numbered list
    MKT3301: "Topic" column in class schedule table
    """
    topics = []

    # AUI-specific section headers where topics appear
    section_patterns = [
        # "Topics to be covered" (FIN3301)
        r'(?:topics?\s*(?:to\s*be\s*)?covered)[:\s]*\n([\s\S]{50,1500}?)(?:\n\s*\d+\.\s*(?:teaching|assessment|evaluation)|\n\s*\n\s*\n)',
        # "Course description" (CSC3374, CSC3331)
        r'(?:course\s*description)[:\s]*\n([\s\S]{100,1500}?)(?:\n\s*(?:course\s*(?:intended|objectives|materials|ILO)|[A-Z]\.\s))',
        # "Topical Outline" (CSC3324, CSC3315)
        r'(?:topical\s*outline)[:\s]*\n([\s\S]{100,2000}?)(?:\n\s*(?:assignment|grading|assessment|exam))',
        # "Class Schedule" (MKT3301, MGT3301, FIN3301)
        r'(?:class\s*schedule|course\s*(?:schedule|outline))[:\s]*\n([\s\S]{100,3000}?)(?:\n\s*(?:\d+\.\s*(?:teaching|assessment)|please\s*note|attendance))',
        # "Course Resources" with bullet items (ACC2301)
        r'(?:course\s*resources)[:\s]*\n([\s\S]{100,1000}?)(?:\n\s*(?:\d+\.\s*(?:class|teaching|assessment)))',
        # Generic weekly schedule
        r'(?:tentative\s*(?:course\s*)?schedule)[:\s]*\n([\s\S]{100,2000}?)(?:\n\s*(?:note|textbook|assessment))',
    ]

    section_text = ""
    for pattern in section_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            section_text = match.group(1)
            break

    if not section_text:
        section_text = text[:3000]

    # Extract topics using multiple AUI patterns
    topic_patterns = [
        # "Part N - Topic: description" (CSC3374)
        r'[Pp]art\s*\d+\s*[-:]\s*(.+?)(?:\n|$)',
        # "Chapter N: Topic" or "Ch. N - Topic" (FIN3301, ACC2301)
        r'(?:Chapter|Ch\.?)\s*\d+\s*[-:–]\s*(.+?)(?:\n|$)',
        # Week/Topic table rows — "Topic Name" after date or week number
        r'(?:\d{1,2}[/-]\d{1,2}[/-]?\d{0,4})\s+(.+?)(?:\s{2,}|\t|\n|$)',
        # Numbered items: "1. Topic" or "1) Topic"
        r'(?:^|\n)\s*\d+[\.\)]\s+(.+?)(?:\n|$)',
        # Bulleted items with actual content
        r'(?:^|\n)\s*[\-\u2022\*]\s+(.+?)(?:\n|$)',
        # "Topic N" or "Topics #" style (MGT3301)
        r'(?:^|\n)\s*(?:Topic\s*#?\s*\d*\s*[-:])?\s*([A-Z][a-zA-Z][\w\s,&]+?)(?:\n|$)',
    ]

    for pattern in topic_patterns:
        for match in re.finditer(pattern, section_text):
            topic = match.group(1).strip()
            topic = re.sub(r'\s+', ' ', topic).rstrip('.')
            # Filter: real topics are 5-100 chars, not dates or junk
            if (5 < len(topic) < 100
                    and not re.match(r'^\d+$', topic)
                    and not re.match(r'^page\s', topic, re.I)
                    and not re.match(r'^(LN|Reading|Lecture)\s*\d', topic, re.I)
                    and not re.match(r'^(quiz|exam|midterm|final|project|assignment|case|homework)', topic, re.I)
                    and not re.match(r'^(spring|fall|holiday|break|review)', topic, re.I)
                    and not re.match(r'^(TR|MW|MWF|Section)', topic)
                    and 'syllabus' not in topic.lower()
                    and 'canvas' not in topic.lower()
                    and '@aui.ma' not in topic.lower()):
                topics.append(topic)

    # Deduplicate while preserving order
    seen = set()
    unique = []
    for t in topics:
        key = t.lower().strip()
        if key not in seen and len(key) > 4:
            seen.add(key)
            unique.append(t)

    return unique[:10] if unique else ["Review all material"]


def extract_syllabus_fast(text: str) -> Dict:
    """
    Fast regex-based extraction. No LLM needed.
    Instant results (<1 second).
    """
    print("[Ingestor] Using fast regex extraction (no LLM)")

    course_code = extract_course_code(text)
    print(f"[Ingestor] Course code: {course_code}")

    course_name = extract_course_name(text, course_code)
    print(f"[Ingestor] Course name: {course_name}")

    dates = extract_dates(text)
    print(f"[Ingestor] Found {len(dates)} dates in PDF")

    deadlines = []
    seen_titles = set()
    for d in dates:
        title, dtype = classify_deadline(d["context"])
        if title and title.lower() not in seen_titles:
            seen_titles.add(title.lower())
            deadlines.append({
                "title": title,
                "date":  d["date"].isoformat(),
                "type":  dtype or "other",
            })
    print(f"[Ingestor] Classified {len(deadlines)} deadlines")

    topics = extract_topics_from_text(text)
    print(f"[Ingestor] Extracted {len(topics)} topics")

    return {
        "course_code": course_code,
        "course_name": course_name,
        "topics":      topics,
        "deadlines":   deadlines,
    }


# ---------------------------------------------------------------------------
# LLM extraction — kept as optional fallback only
# ---------------------------------------------------------------------------

EXTRACTION_SYSTEM_PROMPT = """You are an AUI Registrar Assistant.
Analyze the following university course syllabus text.
Extract the required information and return ONLY a valid JSON object.
No extra text. No markdown. Just the JSON.

Return this exact structure:
{
  "course_code": "e.g. MKT 3301 or CSC 3374",
  "course_name": "full course name",
  "topics": ["topic 1", "topic 2", "topic 3", "topic 4", "topic 5"],
  "deadlines": [
    {
      "title": "Midterm Exam",
      "date": "YYYY-MM-DD or null if not found",
      "type": "exam"
    }
  ]
}

Rules:
- topics: extract 5 to 8 most important topics
- deadlines: extract ALL graded items with dates
- type must be one of: exam, quiz, project, case, homework, other
- Return ONLY the JSON object"""


def extract_syllabus_with_llm(text: str) -> Dict:
    """
    OPTIONAL FALLBACK — only called if regex finds nothing.
    Includes robust JSON recovery for malformed LLM output.
    """
    text_limited = text[:3000]
    user_prompt = (
        f"Extract all course information from this syllabus:\n\n"
        f"{text_limited}\n\nReturn ONLY the JSON object as specified."
    )

    try:
        response = requests.post(
            "http://localhost:11434/api/chat",
            json={
                "model":   "phi3:mini",
                "stream":  False,
                "options": {"num_predict": 400},
                "messages": [
                    {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                    {"role": "user",   "content": user_prompt},
                ],
            },
            timeout=180,
        )

        raw = response.json()["message"]["content"].strip()
        print(f"[Ingestor] LLM raw response:\n{raw[:500]}")

        # Strip markdown fences
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[-1]
            raw = raw.rsplit("```", 1)[0]

        # Find JSON object
        start = raw.find("{")
        end   = raw.rfind("}")
        if start >= 0 and end >= 0:
            json_str = raw[start:end + 1]
        else:
            json_str = raw

        # Try parsing directly
        try:
            result = json.loads(json_str)
            print(f"[Ingestor] LLM JSON parsed successfully")
            return result
        except json.JSONDecodeError:
            pass

        # JSON failed — try fixing common issues
        # Fix trailing commas before ] or }
        fixed = re.sub(r',\s*([}\]])', r'\1', json_str)
        # Fix single quotes to double quotes
        fixed = fixed.replace("'", '"')
        try:
            result = json.loads(fixed)
            print(f"[Ingestor] LLM JSON parsed after cleanup")
            return result
        except json.JSONDecodeError:
            pass

        # Still failed — extract fields individually with regex
        print("[Ingestor] JSON parse failed — extracting fields with regex")
        result = {}

        # Extract course_code
        m = re.search(r'"course_code"\s*:\s*"([^"]+)"', raw)
        if m:
            result["course_code"] = m.group(1).strip()

        # Extract course_name
        m = re.search(r'"course_name"\s*:\s*"([^"]+)"', raw)
        if m:
            result["course_name"] = m.group(1).strip()

        # Extract topics array
        m = re.search(r'"topics"\s*:\s*\[(.*?)\]', raw, re.DOTALL)
        if m:
            topics_raw = m.group(1)
            topics = re.findall(r'"([^"]+)"', topics_raw)
            if topics:
                result["topics"] = topics

        # Extract deadlines array (best effort)
        m = re.search(r'"deadlines"\s*:\s*\[(.*)', raw, re.DOTALL)
        if m:
            dl_raw = m.group(1)
            dl_items = re.findall(
                r'"title"\s*:\s*"([^"]+)".*?"date"\s*:\s*"?([^",}]+)"?.*?"type"\s*:\s*"([^"]+)"',
                dl_raw, re.DOTALL
            )
            if dl_items:
                result["deadlines"] = [
                    {"title": t, "date": d.strip().strip('"'), "type": tp}
                    for t, d, tp in dl_items
                ]

        if result:
            print(f"[Ingestor] Regex-recovered: {list(result.keys())}")
            return result

        return {"error": "Could not parse LLM output"}

    except Exception as e:
        print(f"[Ingestor] LLM extraction failed: {e}")
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# Save to database
# ---------------------------------------------------------------------------

def save_syllabus_to_db(user_id: int, extracted: Dict, db) -> Dict:
    """
    Saves extracted syllabus data to courses and deadlines tables.
    """
    cur = db.cursor()

    course_name = extracted.get("course_name", "Unknown Course")
    course_code = extracted.get("course_code", "")
    topics      = extracted.get("topics", [])
    deadlines   = extracted.get("deadlines", [])

    exam_date = None
    for d in deadlines:
        if d.get("type") == "exam" and d.get("date"):
            try:
                exam_date = date.fromisoformat(d["date"])
                break
            except ValueError:
                pass

    topics_str = ", ".join(topics) if topics else ""

    cur.execute("""
        SELECT course_id FROM courses
        WHERE user_id = %s AND LOWER(course_name) = LOWER(%s)
    """, (user_id, course_name))
    existing = cur.fetchone()

    if existing:
        course_id = existing["course_id"]
        cur.execute("""
            UPDATE courses SET topics = %s, exam_date = %s
            WHERE course_id = %s
        """, (topics_str, exam_date, course_id))
        print(f"[Ingestor] Updated existing course: {course_name}")
    else:
        cur.execute("""
            INSERT INTO courses (user_id, course_name, exam_date, topics)
            VALUES (%s, %s, %s, %s) RETURNING course_id
        """, (user_id, course_name, exam_date, topics_str))
        course_id = cur.fetchone()["course_id"]
        print(f"[Ingestor] Created new course: {course_name} (id={course_id})")

    cur.execute("""
        DELETE FROM deadlines WHERE user_id = %s AND course_id = %s
    """, (user_id, course_id))

    saved_deadlines = []
    for d in deadlines:
        title         = d.get("title", "Deadline")
        deadline_type = d.get("type", "other")
        deadline_date = None
        if d.get("date"):
            try:
                deadline_date = date.fromisoformat(d["date"])
            except ValueError:
                deadline_date = None

        cur.execute("""
            INSERT INTO deadlines (user_id, course_id, title, deadline_date, type)
            VALUES (%s, %s, %s, %s, %s)
        """, (user_id, course_id, title, deadline_date, deadline_type))

        saved_deadlines.append({
            "title": title,
            "date":  d.get("date"),
            "type":  deadline_type,
        })
        print(f"[Ingestor] Saved deadline: {title} ({deadline_type}) — {d.get('date')}")

    db.commit()
    cur.close()

    return {
        "course_id":   course_id,
        "course_name": course_name,
        "course_code": course_code,
        "topics":      topics,
        "deadlines":   saved_deadlines,
        "exam_date":   exam_date.isoformat() if exam_date else None,
    }


# ---------------------------------------------------------------------------
# Full pipeline — extract + save
# ---------------------------------------------------------------------------

def process_syllabus(pdf_path: str, user_id: int, db) -> Dict:
    """
    Full syllabus processing pipeline:
    1. Extract text from PDF
    2. Fast regex extraction (instant)
    3. If regex finds nothing useful, fallback to LLM
    4. Save to database
    """
    print(f"\n[Ingestor] Processing syllabus: {pdf_path}")

    text = extract_pdf_text(pdf_path, max_pages=4)
    if not text:
        return {"error": "Could not extract text from PDF"}

    # Fast regex extraction — NO LLM, instant
    extracted = extract_syllabus_fast(text)

    has_code      = bool(extracted.get("course_code"))
    has_deadlines = len(extracted.get("deadlines", [])) > 0
    has_topics    = (
        len(extracted.get("topics", [])) > 1
        or extracted.get("topics", [""])[0] != "Review all material"
    )

    # Always try LLM if regex got limited results
    # LLM is better at course names, topics, and deadline classification
    need_llm = not has_code or not has_deadlines or not has_topics

    if need_llm:
        print("[Ingestor] Trying LLM for better extraction")
        llm_result = extract_syllabus_with_llm(text)
        if "error" not in llm_result:
            # LLM results override regex when available
            if llm_result.get("course_code"):
                extracted["course_code"] = llm_result["course_code"]
            if llm_result.get("course_name"):
                extracted["course_name"] = llm_result["course_name"]
            if llm_result.get("topics"):
                extracted["topics"] = llm_result["topics"]
            if llm_result.get("deadlines"):
                extracted["deadlines"] = llm_result["deadlines"]
            print("[Ingestor] Merged LLM results into extraction")
        else:
            print(f"[Ingestor] LLM failed, using regex results only")
    else:
        print("[Ingestor] Regex extraction sufficient — skipping LLM")

    result = save_syllabus_to_db(user_id, extracted, db)

    print(f"[Ingestor] Done. Saved {len(result['deadlines'])} deadlines "
          f"for {result['course_name']}")

    return result
