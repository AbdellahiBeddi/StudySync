"""
Add these functions to agent.py

These handle:
1. build_reasoning_narrative() — pure Python, instant, no LLM
2. negotiate_plan() — LLM only for modification requests
3. detect_negotiate_intent() — detects chat-to-edit messages
"""

from datetime import date, timedelta


# ---------------------------------------------------------------------------
# Build reasoning narrative — pure Python, no LLM
# Fast, predictable, impressive in demo
# ---------------------------------------------------------------------------

def build_reasoning_narrative(
    constraint,
    study_plan,
    training_sessions,
    courses,
):
    """
    Builds a human-readable explanation of the plan reasoning.
    Uses Python string templates — no LLM call needed.
    Returns a structured dict the frontend renders immediately.
    """

    today      = date.today()
    load_level = constraint["load_level"]
    observations = []
    warnings     = []

    # ── Academic observations ─────────────────────────────────────────────

    if constraint["urgent_exam"]:
        days = constraint["days_until"]
        exam = constraint["urgent_exam"]

        if days == 0:
            observations.append(
                f"You have a {exam} exam TODAY. "
                f"Training is set to recovery only."
            )
        elif days == 1:
            observations.append(
                f"You have a {exam} exam TOMORROW. "
                f"I blocked today for study and set training to rest."
            )
        elif days <= 2:
            observations.append(
                f"Your {exam} exam is in {days} days. "
                f"I classified this as HIGH load — "
                f"training is reduced to light sessions only."
            )
        elif days <= 5:
            observations.append(
                f"Your {exam} exam is in {days} days. "
                f"I classified this as MODERATE load — "
                f"I kept training at medium intensity "
                f"and prioritized study sessions earlier in the week."
            )
        else:
            observations.append(
                f"Your {exam} exam is in {days} days. "
                f"No immediate pressure — full training load this week."
            )
    else:
        observations.append(
            "No upcoming exams found. "
            "Full training load is available this week."
        )

    # ── Study plan observations ───────────────────────────────────────────

    total_study = sum(len(item["sessions"]) for item in study_plan)

    if study_plan:
        for item in study_plan:
            topic_count   = len(item["topics"])
            session_count = len(item["sessions"])
            days_left     = item["days_until"]

            observations.append(
                f"For {item['course']} I created "
                f"{session_count} study session(s) covering "
                f"{topic_count} topic(s), spread over "
                f"the next {min(days_left, 7)} days."
            )

            # Check if topics are spread well
            if topic_count > days_left:
                warnings.append(
                    f"Warning: You have {topic_count} topics "
                    f"for {item['course']} but only {days_left} days. "
                    f"Some sessions will be combined."
                )
    else:
        observations.append(
            "No study sessions were created. "
            "Add exam dates to your courses to get study sessions."
        )

    # ── Training observations ─────────────────────────────────────────────

    if training_sessions:
        intensity_note = {
            "high":     "light and recovery-focused",
            "moderate": "medium intensity",
            "normal":   "full intensity",
        }.get(load_level, "balanced")

        observations.append(
            f"I selected {len(training_sessions)} training "
            f"session(s) — {intensity_note} — "
            f"scheduled on days with no study or exam conflicts."
        )
    else:
        observations.append(
            "No training sessions were found for your sport "
            "at the current load level."
        )

    # ── Load level headline ───────────────────────────────────────────────

    headlines = {
        "high":     "Your week is academically intense. "
                    "I prioritized study time and kept training light.",
        "moderate": "I found a balance between your exam preparation "
                    "and training schedule.",
        "normal":   "You have a clear week. "
                    "I built a full training and study plan.",
    }
    headline = headlines.get(load_level, "I drafted a plan for your week.")

    # ── Summary ───────────────────────────────────────────────────────────

    summary = (
        f"{total_study} study session(s), "
        f"{len(training_sessions)} training session(s)"
    )
    if constraint["urgent_exam"]:
        summary += f", exam on {constraint['urgent_exam']}"

    return {
        "headline":      headline,
        "observations":  observations,
        "warnings":      warnings,
        "summary":       summary,
        "load_level":    load_level,
        "confirmed":     False,
    }


# ---------------------------------------------------------------------------
# Detect negotiation intent
# Student wants to modify the plan after seeing the draft
# ---------------------------------------------------------------------------

def detect_negotiate_intent(message):
    """
    Returns True if the student is trying to modify the plan.
    Called when a draft plan is pending confirmation.
    """
    msg = message.lower()

    negotiate_triggers = [
        "i want to train more",
        "train more",
        "more training",
        "too tired",
        "move",
        "change",
        "swap",
        "reschedule",
        "skip",
        "not on",
        "instead",
        "different day",
        "adjust",
        "modify",
        "can you change",
        "what if",
        "i prefer",
        "actually",
        "instead of",
        "less study",
        "more study",
    ]

    return any(t in msg for t in negotiate_triggers)


# ---------------------------------------------------------------------------
# Negotiate plan — LLM handles modification requests
# Only called when student wants to change the draft
# ---------------------------------------------------------------------------

def negotiate_plan(
    user,
    current_plan,
    reasoning,
    message,
    constraint,
    courses,
):
    """
    Student wants to modify the draft plan.
    LLM reads the current plan + student request
    and returns a modification suggestion.

    Returns:
    {
        "agent_response": "natural language response",
        "proposed_change": "description of what would change",
        "new_warning": "any new load warnings",
        "requires_confirmation": True
    }
    """
    import requests as req

    # Build context about current plan
    study_count    = sum(
        len(i["sessions"]) for i in current_plan.get("study_plan", [])
    )
    training_count = len(current_plan.get("training_sessions", []))

    system_prompt = f"""You are StudySync — an intelligent 
academic and training planner.

A student has reviewed their draft plan and wants to modify it.

Current plan summary:
- Academic load: {constraint['load_level'].upper()}
- Study sessions: {study_count}
- Training sessions: {training_count}
- {reasoning['summary']}

Agent reasoning:
{chr(10).join(reasoning['observations'])}

Student profile:
- Sport: {user['sport']}

Your job:
1. Understand what the student wants to change
2. Propose a specific modification
3. Mention any load impact (e.g. making Friday heavy load)
4. End with a clear confirmation question

Rules:
- Be specific about WHICH session moves WHERE
- Always mention load impact if relevant  
- Keep response under 80 words
- Never use markdown like ** or #
- End with: "Update calendar?" on its own line
- Respond in English only"""

    user_prompt = f"Student request: {message}"

    try:
        response = req.post(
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
        agent_response = response.json()["message"]["content"]
    except Exception as e:
        agent_response = (
            f"I can adjust that for you. "
            f"Let me know exactly what you would like to change "
            f"and I will update the plan. Update calendar?"
        )

    return {
        "agent_response":        agent_response,
        "requires_confirmation": True,
    }