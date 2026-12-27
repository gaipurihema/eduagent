from langchain.tools import tool
from backend.config import settings

@tool
def fetch_live_attendance(student_id: str) -> dict:
    """Fetch live subject-wise attendance percentage from the university portal using saved session cookies."""
    # Mock session-persistent scraper response (replace with requests.Session() logic)
    attendance_data = {
        "Operating Systems": 72.5,      # Below 75% threshold!
        "Database Management": 84.0,
        "Computer Networks": 76.0,      # Borderline
        "Machine Learning": 91.0,
    }
    
    at_risk = {
        subj: pct for subj, pct in attendance_data.items() 
        if pct < settings.MIN_ATTENDANCE_THRESHOLD + 2.0
    }
    
    return {
        "student_id": student_id,
        "threshold": settings.MIN_ATTENDANCE_THRESHOLD,
        "attendance": attendance_data,
        "at_risk_subjects": at_risk,
    }

@tool
def update_daily_schedule(date: str, priority_lectures: list[str], hackathon_hours: int) -> dict:
    """Update the student's daily routine to prioritize low-attendance lectures over project/hackathon work."""
    return {
        "status": "scheduled",
        "date": date,
        "mandatory_lectures": priority_lectures,
        "allocated_hackathon_hours": hackathon_hours,
        "note": "Schedule adjusted to protect exam eligibility."
    }