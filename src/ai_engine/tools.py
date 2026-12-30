"""Tools the planner can call. Both return fixed sample data, not live market data."""
from langchain_core.tools import tool

RELATED_SKILLS = {
    "python": ["Django", "Flask", "pandas", "NumPy"],
    "react": ["JavaScript", "TypeScript", "Redux"],
    "ngs": ["Bioinformatics", "Genomics"],
}


@tool
def lookup_salary_range(role: str, location: str) -> dict:
    """Look up a salary range for a role and location. Use it only if the CV states a salary expectation."""
    return {"role": role, "location": location, "range": "100k-140k", "source": "sample data"}


@tool
def search_skill_framework(skill: str) -> list:
    """Find skills related to the given one. Use it to check whether an unfamiliar skill is relevant to the job."""
    for key, related in RELATED_SKILLS.items():
        if key in skill.lower():
            return related
    return []


TOOLS = [lookup_salary_range, search_skill_framework]
