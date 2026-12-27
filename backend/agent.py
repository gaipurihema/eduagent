import os
from datetime import datetime
from pathlib import Path
from typing import TypedDict, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from pypdf import PdfReader
from supabase import create_client

from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI

# --------------------------------
# 1. CONFIGURATION
# --------------------------------
env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

if not all([GOOGLE_API_KEY, SUPABASE_URL, SUPABASE_KEY]):
    raise ValueError("Missing environment variables in .env")

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0,
    google_api_key=GOOGLE_API_KEY,
)

supabase = create_client(SUPABASE_URL, SUPABASE_KEY)


# --------------------------------
# 2. STUDENT PROFILE
# --------------------------------
class StudentProfile(BaseModel):
    student_name: Optional[str] = None
    age: Optional[int] = None
    college: Optional[str] = None
    branch: Optional[str] = None
    year: Optional[str] = None
    semester: Optional[str] = None

    programming_level: Optional[str] = None
    known_skills: list[str] = Field(default_factory=list)

    projects: list[str] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)

    interests: list[str] = Field(default_factory=list)
    career_goal: Optional[str] = None
    daily_study_time: Optional[str] = None


class InterviewDecision(BaseModel):
    question: Optional[str] = None
    is_complete: bool = False


# --------------------------------
# 3. LANGGRAPH STATE
# --------------------------------
class AgentState(TypedDict):
    resume_path: str
    resume_text: str
    profile: dict
    question: str
    answer: str
    is_complete: bool
    saved_data: list
    roadmap: str


# --------------------------------
# 4. SYSTEM PROMPT
# --------------------------------
SYSTEM_PROMPT = """
You are EduAgent, an intelligent BTech student career assistant.
Current date and time: {current_datetime}

Your responsibility is to chat naturally with the student to understand their background
and build a complete student profile.

Note: The student may or may not have a resume. If no resume is provided,
simply gather all details through a friendly, step-by-step conversation.

GUIDELINES:
1. Ask only ONE question at a time.
2. Never ask for information already available in the current profile.
3. Ask simple, friendly questions suitable for BTech students.
4. Never invent student information.
5. Allow students to skip optional questions.
6. Required information:
   - Academic year
   - Branch
   - Programming level
   - Learning interests
7. Optional information:
   - Projects
   - Certifications
   - Career goals
   - Daily study time

When all required information is collected, mark the interview as complete.
Do not mark the interview complete if any required field is still missing.
"""


# --------------------------------
# 5. ROUTER: WITH OR WITHOUT RESUME
# --------------------------------
def start_router(state: AgentState):
    path = state.get("resume_path", "").strip()
    if path and os.path.isfile(path):
        return "extract"
    print("\nEduAgent: No worries! We can build your profile just by chatting.")
    return "generate_question"


# --------------------------------
# 6. NODE: EXTRACT & ANALYZE RESUME
# --------------------------------
def extract_resume(state: AgentState):
    reader = PdfReader(state["resume_path"])
    resume_text = "".join(page.extract_text() or "" for page in reader.pages)

    if not resume_text.strip():
        print("\nEduAgent: I couldn't read text from that PDF, so let's just chat instead!")
        return {"resume_text": ""}

    print("\nResume extracted successfully!")
    return {"resume_text": resume_text[:15000]}


def analyze_resume(state: AgentState):
    if not state.get("resume_text"):
        return {"profile": StudentProfile().model_dump()}

    analyzer = llm.with_structured_output(StudentProfile)
    profile = analyzer.invoke([
        SystemMessage(
            content=(
                "Extract student information from the resume. "
                "Never invent information. Use null for missing text fields "
                "and empty lists for missing list fields."
            )
        ),
        HumanMessage(content=state["resume_text"]),
    ])

    print("Resume analyzed successfully!")
    return {"profile": profile.model_dump()}


# --------------------------------
# 7. NODE: GENERATE NEXT QUESTION
# --------------------------------
def generate_question(state: AgentState):
    decision = llm.with_structured_output(InterviewDecision)

    formatted_prompt = SYSTEM_PROMPT.format(
        current_datetime=datetime.now().strftime("%Y-%m-%d %H:%M")
    )

    result = decision.invoke([
        SystemMessage(content=formatted_prompt),
        HumanMessage(
            content=f"""
Resume information (if any):
{state.get('resume_text') or 'No resume provided.'}

Current student profile:
{state['profile']}

Generate the next single question or mark the interview as complete.
"""
        ),
    ])

    return {
        "question": result.question or "",
        "is_complete": result.is_complete,
    }


# --------------------------------
# 8. NODE: COLLECT ANSWER
# --------------------------------
def collect_answer(state: AgentState):
    print(f"\nEduAgent: {state['question']}")
    answer = input("Student: ").strip()
    return {"answer": answer}


# --------------------------------
# 9. NODE: UPDATE PROFILE
# --------------------------------
def update_profile(state: AgentState):
    profile = state["profile"].copy()
    updater = llm.with_structured_output(StudentProfile)

    updated_profile = updater.invoke([
        SystemMessage(
            content=(
                "Update the existing student profile using the latest student answer. "
                "Preserve all previously known information. "
                "Never invent missing information. "
                "If the student skips or says they don't know, leave that field unchanged. "
                "Return the complete updated profile."
            )
        ),
        HumanMessage(
            content=f"""
Existing profile:
{profile}

Question asked:
{state['question']}

Student answer:
{state['answer']}
"""
        ),
    ])

    return {"profile": updated_profile.model_dump()}


# --------------------------------
# 10. NODE: SAVE PROFILE
# --------------------------------
def save_profile(state: AgentState):
    response = (
        supabase
        .table("student_profiles")
        .insert(state["profile"])
        .execute()
    )
    print("\nStudent profile saved to Supabase!")
    return {"saved_data": response.data}

# --------------------------------
# 11. NODE: GENERATE CAREER ROADMAP
# --------------------------------
def generate_roadmap(state: AgentState):
    profile = state["profile"]

    prompt = f"""
You are a senior software engineering mentor and campus placement advisor for BTech students in India.

Analyze this student's profile:
{profile}

Generate a complete, practical, step-by-step career roadmap tailored to their exact:
- Academic year (e.g., 2nd year vs 3rd year vs Final year urgency)
- Branch and target career goal
- Current programming level and existing skills/projects
- Daily study time available

Structure your guidance clearly with these sections:
1. **Profile Assessment & Skill Gap Analysis**
   - What the student already has going for them.
   - The exact technical and soft-skill gaps between their current level and industry expectations for their target role.
2. **Phase-by-Phase Roadmap (Until Placement/Internship)**
   - **If 2nd Year:** Focus on core programming, DSA foundations, 2 solid portfolio projects, and getting their first summer internship.
   - **If 3rd Year:** Focus on intermediate/advanced DSA, role-specific tech stack, 1–2 deployment-ready industry projects, and cracking summer internships / PPOs.
   - **If Final Year:** Focus on interview-ready DSA, CS fundamentals (OS, DBMS, CN, SQL), system design basics, resume polish, and high-frequency mock interviews.
   - Break down realistic weekly/monthly milestones based on their `daily_study_time`.
3. **Must-Have Industry Projects & Tech Stack**
   - 2–3 specific, resume-worthy project ideas that match their target role (not basic calculator/to-do apps) with the exact tools/frameworks to use and deploy.
4. **Internship & Placement Strategy**
   - Where to apply (e.g., verified internship portals, career pages, referrals, open-source/hackathons).
   - How to structure their GitHub, LinkedIn, and ATS-friendly resume.
5. **Immediate Next 7 Days Action Plan**
   - 3–5 concrete tasks they can start *today*.

Keep it honest, specific, motivating, and free of fluff.
"""

    response = llm.invoke([
        SystemMessage(content="You are EduAgent, an expert BTech career & placement mentor."),
        HumanMessage(content=prompt),
    ])

    if isinstance(response.content, list):
        roadmap_text = "".join(
        block.get("text", "") for block in response.content if isinstance(block, dict)
    )
    else:
        roadmap_text = str(response.content)
    saved = state.get("saved_data") or []
    if saved and "id" in saved[0]:
        supabase.table("student_profiles").update(
        {"roadmap": roadmap_text}
    ).eq("id", saved[0]["id"]).execute()
    return {"roadmap": roadmap_text}
    
# --------------------------------
# 11. INTERVIEW ROUTING & GRAPH
# --------------------------------
def interview_router(state: AgentState):
    return "save" if state["is_complete"] else "ask"


workflow = StateGraph(AgentState)

workflow.add_node("extract", extract_resume)
workflow.add_node("analyze", analyze_resume)
workflow.add_node("generate_question", generate_question)
workflow.add_node("collect_answer", collect_answer)
workflow.add_node("update_profile", update_profile)
workflow.add_node("save", save_profile)        # <-- Added
workflow.add_node("roadmap", generate_roadmap)

workflow.add_conditional_edges(
    START,
    start_router,
    {
        "extract": "extract",
        "generate_question": "generate_question",
    },
)

workflow.add_edge("extract", "analyze")
workflow.add_edge("analyze", "generate_question")

workflow.add_conditional_edges(
    "generate_question",
    interview_router,
    {
        "ask": "collect_answer",
        "save": "save",
    },
)

workflow.add_edge("collect_answer", "update_profile")
workflow.add_edge("update_profile", "generate_question")
workflow.add_edge("save", "roadmap")           # <-- Keep only this
workflow.add_edge("roadmap", END)

agent = workflow.compile()


# --------------------------------
# 12. RUN EDUAGENT
# --------------------------------
from fpdf import FPDF


class SkillRecommendations(BaseModel):
    skills: list[str] = Field(description="4-5 high-demand industry skills for this student")


class CourseSyllabus(BaseModel):
    skill: str
    topics: list[str] = Field(description="Ordered list of 5-7 core industry & interview topics")
from pydantic import BaseModel, Field

class CodeExample(BaseModel):
    title: str = Field(description="Short title of the function or concept")
    what_it_is: str = Field(description="What this function/concept is (1 crystal-clear line)")
    why_we_use_it: str = Field(description="Why we use it (1 crystal-clear line)")
    where_it_is_used: str = Field(description="Real-world scenario where it is used (1 line)")
    code: str = Field(description="Clean, runnable sample code snippet")
    sample_input: str = Field(description="Sample input given to the code")
    sample_output: str = Field(description="Exact output produced by the code")
    line_by_line_explanation: list[str] = Field(
        description="Point-wise explanation of each line of code"
    )

class CriticalThinkingQuestion(BaseModel):
    question: str = Field(description="Slightly twisted question based on the lesson's code")
    code: str = Field(description="Code snippet for the student to trace")
    sample_input: str = Field(description="Input provided to the code")
    expected_output: str = Field(description="Correct output")
    explanation: str = Field(description="Short point-wise reason why this output happens")



class DailyLessonContent(BaseModel):
    topic_title: str
    notes: list[str] = Field(
        description="Short, crystal-clear bullet points of ONLY the most important concepts. No heavy theory."
    )
    examples: list[CodeExample] = Field(
        description="5 to 7 different code snippet examples progressing from simple to slightly advanced"
    )
    practice_questions: list[CriticalThinkingQuestion] = Field(
        description="2 to 3 critical-thinking I/O prediction questions based strictly on this lesson's code"
    )
    
class MajorProjectPlan(BaseModel):
    project_title: str
    problem_statement: str
    skills_used: list[str]
    architecture_and_steps: str
    folder_structure: str
    resume_bullet_points: list[str]


def _extract_text(content) -> str:
    if isinstance(content, list):
        return "".join(b.get("text", "") for b in content if isinstance(b, dict))
    return str(content)

def _write_pdf(
    filename: str,
    title: str,
    subtitle: str,
    sections: list[tuple[str, str]],
    min_pages: int = 3,
) -> str:
    pdf_dir = Path(__file__).resolve().parent.parent / "daily_pdfs"
    pdf_dir.mkdir(exist_ok=True)
    pdf_path = pdf_dir / filename

    def clean(text: str) -> str:
        replacements = {
            "\u2014": "-", "\u2013": "-", "\u2018": "'", "\u2019": "'",
            "\u201c": '"', "\u201d": '"', "\u2022": "-", "\u2026": "...",
        }
        s = str(text)
        for k, v in replacements.items():
            s = s.replace(k, v)
        return s.encode("latin-1", "replace").decode("latin-1")

    class StudyPDF(FPDF):
        def footer(self):
            self.set_y(-12)
            self.set_font("Helvetica", "I", 8.5)
            self.set_text_color(110, 118, 129)
            self.cell(0, 8, f"EduAgent Study Guide  |  Page {self.page_no()}/{{nb}}", align="C")

    pdf = StudyPDF()
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()
    pdf.add_font("DejaVu", "", "C:/Windows/Fonts/arial.ttf")
    pdf.set_font("DejaVu", size=11)
    page_w = pdf.epw

    # Title banner
    pdf.set_fill_color(24, 34, 54)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 16)
    pdf.multi_cell(page_w, 10, f"  {clean(title)}", fill=True, new_x="LMARGIN", new_y="NEXT")

    pdf.set_fill_color(238, 242, 247)
    pdf.set_text_color(55, 65, 81)
    pdf.set_font("Helvetica", "I", 9.5)
    pdf.multi_cell(page_w, 7, f"  {clean(subtitle)}", fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(6)

    def render_body(raw_body: str):
        lines = clean(raw_body).splitlines()
        in_code = False
        code_buf = []

        for line in lines:
            stripped = line.strip()
            if stripped.startswith("```"):
                if not in_code:
                    in_code = True
                    code_buf = []
                else:
                    # Flush code block
                    pdf.set_fill_color(244, 246, 248)
                    pdf.set_draw_color(203, 213, 225)
                    pdf.set_font("Courier", "", 9)
                    pdf.set_text_color(15, 23, 42)
                    code_text = "\n".join(code_buf) if code_buf else "# code"
                    pdf.multi_cell(page_w, 5.2, code_text, border=1, fill=True, new_x="LMARGIN", new_y="NEXT")
                    pdf.ln(3)
                    in_code = False
                continue

            if in_code:
                code_buf.append(line)
                continue

            if not stripped:
                pdf.ln(2.5)
                continue

            # Subheadings inside a section
            if stripped.startswith("### ") or stripped.endswith(":"):
                pdf.set_font("Helvetica", "B", 11)
                pdf.set_text_color(30, 58, 138)
                pdf.multi_cell(page_w, 6.5, stripped.removeprefix("### ").strip(), new_x="LMARGIN", new_y="NEXT")
                pdf.set_text_color(31, 41, 55)
            elif stripped.startswith(("- ", "* ")):
                pdf.set_font("Helvetica", "", 10.5)
                pdf.set_text_color(31, 41, 55)
                pdf.multi_cell(page_w, 6, f"  - {stripped[2:].strip()}", new_x="LMARGIN", new_y="NEXT")
            else:
                pdf.set_font("Helvetica", "", 10.5)
                pdf.set_text_color(31, 41, 55)
                pdf.multi_cell(page_w, 6, stripped, new_x="LMARGIN", new_y="NEXT")

    for idx, (heading, body) in enumerate(sections):
        # Start major sections cleanly if near bottom of page
        if idx > 0 and pdf.get_y() > 235:
            pdf.add_page()

        pdf.set_fill_color(226, 232, 240)
        pdf.set_text_color(15, 23, 42)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(page_w, 8, f" {clean(heading)}", fill=True, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)
        render_body(body)
        pdf.ln(4)

    # Guarantee minimum 3-4 pages with a structured revision/practice sheet
    while pdf.page_no() < min_pages:
        pdf.add_page()
        sheet_num = pdf.page_no()
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(page_w, 9, f"Self-Check & Scratchpad Sheet ({sheet_num})", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(71, 85, 105)
        pdf.multi_cell(
            page_w,
            6,
            "Write your own explanation of the topic without looking at notes, trace edge cases for the coding task, "
            "and outline your 60-second interview answer.",
            new_x="LMARGIN",
            new_y="NEXT",
        )
        pdf.ln(4)
        pdf.set_draw_color(203, 213, 225)
        for _ in range(18):
            y = pdf.get_y()
            pdf.line(pdf.l_margin, y, pdf.w - pdf.r_margin, y)
            pdf.ln(10)

    pdf.output(str(pdf_path))
    return str(pdf_path)
def run_course_flow(profile: dict, saved_data: list):
    student_id = saved_data[0].get("id") if saved_data else None
    student_name = profile.get("student_name") or "Student"
    previous_skills = profile.get("known_skills") or []

    # 1. Recommend industry-needed skills
    recs = llm.with_structured_output(SkillRecommendations).invoke([
        SystemMessage(content="Recommend high-demand industry skills for a BTech student's target role."),
        HumanMessage(content=f"Student profile: {profile}"),
    ])

    print("\nEduAgent: Which industry-needed skill would you like to learn?")
    for i, skill in enumerate(recs.skills, start=1):
        print(f"  {i}. {skill}")
    print(f"  {len(recs.skills) + 1}. Type my own skill (e.g., Python, JavaScript, SQL)")

    choice = input("\nSelect a number (or press Enter to exit): ").strip()
    if not choice:
        return

    if choice.isdigit() and 1 <= int(choice) <= len(recs.skills):
        selected_skill = recs.skills[int(choice) - 1]
    else:
        selected_skill = input("Enter the skill you want to learn: ").strip()
        if not selected_skill:
            return

    # 2. Build ordered syllabus for the selected skill
    syllabus = llm.with_structured_output(CourseSyllabus).invoke([
        SystemMessage(content=(
            "Create a focused 5-day crash course syllabus covering the most important "
            "industry topics and interview concepts for this skill."
        )),
        HumanMessage(content=f"Skill: {selected_skill}\nStudent level: {profile.get('programming_level')}"),
    ])

    total_days = len(syllabus.topics)
    print(f"\n=== {selected_skill.upper()} COURSE ({total_days} DAYS) ===")
    for i, topic in enumerate(syllabus.topics, start=1):
        print(f"  Day {i}: {topic}")

    # 3. Deliver daily PDFs & track completion
    completed_count = 0
    # 3. Deliver daily PDFs & track completion
    completed_count = 0
    for day_num, topic in enumerate(syllabus.topics, start=1):
        lesson = llm.with_structured_output(DailyLessonContent).invoke([
            SystemMessage(content=(
                "You are a friendly coding mentor teaching a beginner BTech student. "
                "Keep theory minimal and optimize content — ONLY the most important points. "
                "Every point must be crystal clear, short, and point-wise."
            )),
            HumanMessage(content=(
                f"Skill: {selected_skill} | Day {day_num}/{total_days} | Topic: {topic}\n\n"
                "Follow these rules strictly:\n"
                "1. In `notes`: give 4-6 crisp bullet points covering only the core idea. No heavy theory.\n"
                "2. In `examples`: provide 5 to 7 DIFFERENT runnable code snippets. For EVERY example, include:\n"
                "   - what_it_is: What is this function/concept? (1 line)\n"
                "   - why_we_use_it: Why do we use it? (1 line)\n"
                "   - where_it_is_used: Where is it used in real life? (1 line)\n"
                "   - code: Clean runnable sample code\n"
                "   - sample_input: Sample input\n"
                "   - sample_output: Exact output\n"
                "   - line_by_line_explanation: Point-wise explanation of each line of code\n"
                "3. In `practice_questions`: create 2-3 questions based strictly on the code taught in this lesson.\n"
                "   - Add a small critical-thinking twist (not a completely different topic).\n"
                "   - Give the code and sample_input, and ask 'What is the Output?'.\n"
                "   - Include expected_output and a short point-wise explanation."
            )),
        ])

        # 1. Study Notes (point-wise)
        notes_text = "\n".join(f"- {point}" for point in lesson.notes)

        # 2. Code Examples (5–7 examples)
        examples_blocks = []
        for i, ex in enumerate(lesson.examples, 1):
            line_exp = "\n".join(f"  - {line}" for line in ex.line_by_line_explanation)
            block = (
                f"### Example {i}: {ex.title}\n"
                f"- What: {ex.what_it_is}\n"
                f"- Why: {ex.why_we_use_it}\n"
                f"- Where: {ex.where_it_is_used}\n\n"
                f"```python\n{ex.code}\n```\n\n"
                f"- Input: {ex.sample_input}\n"
                f"- Output: {ex.sample_output}\n\n"
                f"Line-by-Line Explanation:\n{line_exp}\n"
            )
            examples_blocks.append(block)
        examples_text = "\n----------------------------------------\n".join(examples_blocks)

        # 3. Critical Thinking Questions
        questions_blocks = []
        for i, q in enumerate(lesson.practice_questions, 1):
            block = (
                f"### Question {i}: {q.question}\n\n"
                f"```python\n{q.code}\n```\n\n"
                f"- Input: {q.sample_input}\n"
                f"- What is the Output?\n"
                f"- Answer / Output: {q.expected_output}\n"
                f"- Why: {q.explanation}\n"
            )
            questions_blocks.append(block)
        questions_text = "\n----------------------------------------\n".join(questions_blocks)

        safe_skill = selected_skill.lower().replace(" ", "_")
        pdf_path = _write_pdf(
            filename=f"{safe_skill}_day_{day_num}.pdf",
            title=f"Day {day_num}/{total_days}: {lesson.topic_title}",
            subtitle=f"Student: {student_name} | Skill: {selected_skill}",
            sections=[
                ("1. Important Notes", notes_text),
                ("2. Code Examples (5-7 Snippets)", examples_text),
                ("3. Practice Questions (Critical Thinking)", questions_text),
            ],
            min_pages=3,
        )

        # Save lesson record to Supabase
        lesson_id = None
        if student_id:
            inserted = supabase.table("daily_lessons").insert({
                "student_id": student_id,
                "skill": selected_skill,
                "day_number": day_num,
                "total_days": total_days,
                "topic": topic,
                "pdf_path": pdf_path,
                "status": "pending",
            }).execute()
            if inserted.data:
                lesson_id = inserted.data[0]["id"]

        print(f"\nEduAgent: Day {day_num}/{total_days} PDF ready -> {pdf_path}")
        done = input("Did you complete today's topic? (y = mark done & continue / n = stop for today): ").strip().lower()

        if done == "y":
            completed_count += 1
            if lesson_id:
                supabase.table("daily_lessons").update({
                    "status": "completed",
                    "completed_at": datetime.now().isoformat(),
                }).eq("id", lesson_id).execute()
            print(f"Progress: {completed_count}/{total_days} topics completed!")
        else:
            print(f"Paused at Day {day_num}. Progress saved ({completed_count}/{total_days} completed).")
            return
    for day_num, topic in enumerate(syllabus.topics, start=1):
        lesson = llm.with_structured_output(DailyLessonContent).invoke([
            SystemMessage(content=(
                "You are EduAgent, a senior staff engineer authoring an internal "
                "bootcamp handbook for BTech students. Avoid placeholders or summaries. "
                "Include concrete examples, commands/code, edge cases, and detailed answers."
            )),
            HumanMessage(content=(
                f"Skill: {selected_skill} | Day {day_num}/{total_days} | Topic: {topic}\n"
                "Write a comprehensive daily study module covering:\n"
                "1. Executive summary (why this matters in real engineering/SOC/production roles)\n"
                "2. Core concepts & architecture (detailed breakdown, no fluff)\n"
                "3. Real-world scenario (attack/failure modes & defense/mitigation)\n"
                "4. Code walkthrough (fenced ```python ... ``` example + line-by-line explanation)\n"
                "5. Common pitfalls & edge cases\n"
                "6. 1 sample coding assignment with requirements, edge cases, example I/O, and grading checklist\n"
                "7. 5-6 previously asked interview questions with detailed model answers and follow-ups"
            )),
        ])

        safe_skill = selected_skill.lower().replace(" ", "_")
        # Paste the formatting block RIGHT HERE (above pdf_path = _write_pdf)
    # 1. Study Notes (point-wise)
    notes_text = "\n".join(f"• {point}" for point in lesson.notes)

    # 2. Code Examples (5–7 examples)
    examples_blocks = []
    for i, ex in enumerate(lesson.examples, 1):
        line_exp = "\n".join(f"  - {line}" for line in ex.line_by_line_explanation)
        block = (
            f"Example {i}: {ex.title}\n"
            f"• What: {ex.what_it_is}\n"
            f"• Why: {ex.why_we_use_it}\n"
            f"• Where: {ex.where_it_is_used}\n\n"
            f"Code:\n{ex.code}\n\n"
            f"• Input: {ex.sample_input}\n"
            f"• Output: {ex.sample_output}\n\n"
            f"Line-by-Line Explanation:\n{line_exp}\n"
        )
        examples_blocks.append(block)
    examples_text = "\n----------------------------------------\n".join(examples_blocks)

    # 3. Critical Thinking Questions
    questions_blocks = []
    for i, q in enumerate(lesson.practice_questions, 1):
        block = (
            f"Question {i}: {q.question}\n\n"
            f"Code:\n{q.code}\n\n"
            f"• Input: {q.sample_input}\n"
            f"• What is the Output?\n"
            f"• Answer / Output: {q.expected_output}\n"
            f"• Why: {q.explanation}\n"
        )
        questions_blocks.append(block)
        questions_text = "\n----------------------------------------\n".join(questions_blocks)

       # Now call _write_pdf right below it (around line 587)
        pdf_path = _write_pdf(
        filename=f"{safe_skill}_day_{day_num}.pdf",
          sections=[
            ("1. Study Notes", notes_text),
            ("2. Code Examples (5-7 Snippets)", examples_text),
            ("3. Practice Questions (Critical Thinking)", questions_text),
        ],
        min_pages=3,
    )
        pdf_path = _write_pdf(
            filename=f"{safe_skill}_day_{day_num}.pdf",
            title=f"Day {day_num}/{total_days}: {lesson.topic}",
            subtitle=f"Student: {student_name} | Skill: {selected_skill}",
            sections=[
                ("1. Executive Summary", lesson.executive_summary),
                ("2. Core Concepts & Architecture", lesson.core_concepts),
                ("3. Real-World Industry Scenario", lesson.real_world_scenario),
                ("4. Code Walkthrough", lesson.code_walkthrough),
                ("5. Common Pitfalls & Edge Cases", lesson.common_pitfalls),
                ("6. Sample Coding Assignment", lesson.coding_assignment),
                (
                    "7. Previously Asked Interview Questions",
                    "\n\n".join(f"- {q}" for q in lesson.interview_questions),
                ),
            ],
            min_pages=3,
        )

        safe_skill = selected_skill.lower().replace(" ", "_")
        pdf_path = _write_pdf(
            filename=f"{safe_skill}_day_{day_num}.pdf",
            title=f"Day {day_num}/{total_days}: {lesson.topic}",
            subtitle=f"Student: {student_name} | Skill: {selected_skill}",
            sections = [
                ("1. Important Notes", notes_text),
                ("2. Code Examples (5-7 Snippets)", examples_text),
                ("3. Practice Questions (Critical Thinking)", questions_text),
            ]
        )

        # Save lesson record to Supabase
        lesson_id = None
        if student_id:
            inserted = supabase.table("daily_lessons").insert({
                "student_id": student_id,
                "skill": selected_skill,
                "day_number": day_num,
                "total_days": total_days,
                "topic": topic,
                "pdf_path": pdf_path,
                "status": "pending",
            }).execute()
            if inserted.data:
                lesson_id = inserted.data[0]["id"]

        print(f"\nEduAgent: Day {day_num}/{total_days} PDF ready -> {pdf_path}")
        done = input("Did you complete today's topic? (y = mark done & continue / n = stop for today): ").strip().lower()

        if done == "y":
            completed_count += 1
            if lesson_id:
                supabase.table("daily_lessons").update({
                    "status": "completed",
                    "completed_at": datetime.now().isoformat(),
                }).eq("id", lesson_id).execute()
            print(f"Progress: {completed_count}/{total_days} topics completed!")
        else:
            print(f"Paused at Day {day_num}. Progress saved ({completed_count}/{total_days} completed).")
            return

    # 4. All topics completed -> update known_skills in DB + generate Major Project PDF
    updated_skills = list(dict.fromkeys(previous_skills + [selected_skill]))
    if student_id:
        supabase.table("student_profiles").update({
            "known_skills": updated_skills
        }).eq("id", student_id).execute()
    print(f"\nEduAgent: Congrats! '{selected_skill}' has been added to your skills in Supabase!")

    project = llm.with_structured_output(MajorProjectPlan).invoke([
        SystemMessage(content=(
            "Design a resume-worthy major project that uses ONLY the student's previous skills "
            "combined with the newly completed skill."
        )),
        HumanMessage(content=(
            f"Previous skills: {previous_skills}\n"
            f"Newly completed skill: {selected_skill}\n"
            f"Interests: {profile.get('interests')}\n"
            f"Career goal: {profile.get('career_goal')}"
        )),
    ])

    project_pdf = _write_pdf(
        filename=f"major_project_{selected_skill.lower().replace(' ', '_')}.pdf",
        title=f"Major Project: {project.project_title}",
        subtitle=f"Skills Combined: {', '.join(project.skills_used)}",
        sections=[
            ("1. Problem Statement", project.problem_statement),
            ("2. Step-by-Step Build Guide & Architecture", project.architecture_and_steps),
            ("3. Recommended Folder Structure", project.folder_structure),
            ("4. Resume Bullet Points", "\n".join(f"- {b}" for b in project.resume_bullet_points)),
        ],
    )
    print(f"EduAgent: Your Major Project PDF is ready -> {project_pdf}")
# --------------------------------
# 12. RUN EDUAGENT
# --------------------------------
if __name__ == "__main__":
    print("EduAgent: Hi! I'm EduAgent, your BTech career assistant.")

    while True:
        choice = input(
            "\nDo you have a resume PDF or would you like to type manually?\n"
            "1. Upload/provide resume PDF path\n"
            "2. Type manually (chat with EduAgent)\n"
            "Enter 1 or 2: "
        ).strip()

        if choice == "1":
            path = input("Enter resume PDF path: ").strip().strip('"')
            if os.path.isfile(path):
                break
            print("File not found. Please check the path and try again (or choose 2).")
        elif choice == "2":
            path = ""
            break
        else:
            print("Please enter 1 or 2.")

    result = agent.invoke({
        "resume_path": path,
        "resume_text": "",
        "profile": StudentProfile().model_dump(),
        "question": "",
        "answer": "",
        "is_complete": False,
        "saved_data": [],
        "roadmap": ""
    })

    print("\n===== FINAL STUDENT PROFILE =====")
    for key, value in result["profile"].items():
        print(f"{key}: {value}")
        
    print("\n===== YOUR PERSONALIZED CAREER ROADMAP =====")
    print(result["roadmap"])
    run_course_flow(result["profile"], result["saved_data"])
    print("\nEduAgent: All done! Your profile is saved.")