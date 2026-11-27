"""Generate a small, fully documented synthetic STRESS-TEST set (not used for training).

Purpose: the public dataset is long US-style resumes for ~6 job families. CampusPe
will test on unseen profiles, so we check behaviour on short, modern, India-style
profiles, unseen roles/skills, and resumes with missing information.

Ground truth is set BY CONSTRUCTION (rule documented in DATA.md):
  strong   : all mandatory skills, years >= required, degree >= required  -> Suitable
  partial  : about half the mandatory skills, years 0-1 below required      -> Partially Suitable
  weak     : skills from an unrelated role                               -> Unsuitable
  missing  : strong skill set but NO years and NO degree written           -> Suitable (info missing,
             predict() must report it as "not stated", not as a mismatch)
Run:  python data/synthetic/make_synthetic.py   -> data/synthetic/stress_cases.csv
"""
import csv
import os
import random

SEED = 42
ROLES = {
    # role: (domain, mandatory, preferred, years, degree_text)
    "Python Backend Developer": ("software", ["Python", "Django", "REST APIs", "SQL", "Git"], ["Docker", "AWS"], 2, "Bachelor's degree in Computer Science"),
    "Data Analyst": ("data", ["SQL", "Excel", "Power BI", "statistics"], ["Python", "Tableau"], 1, "Bachelor's degree"),
    "Staff Accountant": ("finance", ["accounting", "GAAP", "account reconciliation", "general ledger", "Excel"], ["CPA", "QuickBooks"], 3, "Bachelor's degree in Accounting"),
    "Frontend Engineer": ("software", ["JavaScript", "React", "HTML", "CSS"], ["TypeScript", "Git"], 2, "Bachelor's degree"),
    "Machine Learning Engineer": ("data", ["Python", "machine learning", "deep learning", "SQL"], ["AWS", "Docker"], 1, "Bachelor's degree in Engineering"),
    "Registered Nurse": ("healthcare", ["nursing", "patient care", "medical records"], ["phlebotomy"], 2, "Bachelor's degree in Nursing"),
    "Sales Executive": ("business", ["sales", "CRM", "customer service", "communication skills"], ["lead generation"], 1, "Bachelor's degree"),
    "Mechanical Design Engineer": ("engineering", ["AutoCAD", "mechanical design", "quality inspection"], ["SolidWorks"], 3, "Bachelor's degree in Mechanical Engineering"),
    # Unseen role whose core skills are NOT in our taxonomy (tests unfamiliar skills)
    "LLM Application Engineer": ("software", ["Python", "LangChain", "retrieval augmented generation", "vector databases"], ["FastAPI"], 1, "Bachelor's degree"),
}
UNRELATED = {  # role -> role used to build the "weak" candidate
    "Python Backend Developer": "Registered Nurse", "Data Analyst": "Mechanical Design Engineer",
    "Staff Accountant": "Frontend Engineer", "Frontend Engineer": "Staff Accountant",
    "Machine Learning Engineer": "Sales Executive", "Registered Nurse": "Python Backend Developer",
    "Sales Executive": "Mechanical Design Engineer", "Mechanical Design Engineer": "Data Analyst",
    "LLM Application Engineer": "Staff Accountant",
}
NAMES = ["Ananya Rao", "Rahul Verma", "Priya Nair", "Arjun Mehta", "Sneha Iyer", "Karthik Reddy",
         "Divya Sharma", "Vikram Singh", "Meera Pillai", "Rohan Gupta", "Fatima Shaikh", "Aditya Kulkarni"]
COLLEGES = ["VIT Vellore", "Anna University", "Osmania University", "Pune University", "Amity University"]
COMPANIES = ["Infosys", "TCS", "a Bengaluru startup", "Wipro", "a Hyderabad fintech", "Zoho", "Accenture"]


def jd_text(role, spec, rng):
    _, mand, pref, years, degree = spec
    intro = rng.choice(["We are hiring a", "Our team is looking for a", "Join us as a"])
    return (f"{role}\n{intro} {role} to work on real customer problems.\n"
            f"Requirements:\n- {years}+ years of experience as a {role.lower()} or similar\n"
            + "".join(f"- Hands-on experience with {s}\n" for s in mand)
            + f"- {degree} required\n"
            + "Preferred:\n" + "".join(f"- {s} is a plus\n" for s in pref)
            + "Location: Bengaluru / Remote.")


def resume_text(name, title, skills, years, degree, rng, show_years=True, show_degree=True):
    lines = [name, f"Summary\n{title} who enjoys building reliable work and learning quickly."]
    if show_years:
        lines.append(f"{years} years of professional experience.")
    lines.append("Skills\n" + ", ".join(skills))
    if show_years and years > 0:
        end = 2026
        start = end - years
        lines.append(f"Experience\n{title}, {rng.choice(COMPANIES)} 06/{start} - Present\n"
                     f"Worked with {', '.join(skills[:3])} on production projects.")
    else:
        lines.append(f"Projects\nBuilt a project using {', '.join(skills[:3])}.")
    if show_degree:
        lines.append(f"Education\n{degree}, {rng.choice(COLLEGES)}")
    return "\n".join(lines)


def main():
    rng = random.Random(SEED)
    rows = []
    for role, spec in ROLES.items():
        _, mand, pref, years, degree = spec
        for v in range(3):  # 3 variants per scenario
            jd = jd_text(role, spec, rng)
            name = rng.choice(NAMES)
            strong = resume_text(name, role, mand + pref[: v % 2 + 1], years + rng.randint(1, 4), degree, rng)
            half = mand[: max(1, len(mand) // 2)]
            partial = resume_text(name, f"Junior {role}", half + ["communication skills"],
                                  max(0, years - rng.randint(0, 1)), degree, rng)
            other = UNRELATED[role]
            o = ROLES[other]
            weak = resume_text(name, other, o[1] + o[2], o[3] + 2, o[4], rng)
            missing = resume_text(name, role, mand, 0, degree, rng, show_years=False, show_degree=False)
            for scen, res, lab in [("strong", strong, "Suitable"), ("partial", partial, "Partially Suitable"),
                                   ("weak", weak, "Unsuitable"), ("missing_info", missing, "Suitable")]:
                rows.append({"case_id": f"{role[:12].replace(' ', '_')}_{scen}_{v}", "role": role,
                             "domain": spec[0], "scenario": scen, "label": lab, "resume": res, "jd": jd})
    out = os.path.join(os.path.dirname(__file__), "stress_cases.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} cases -> {out}")


if __name__ == "__main__":
    main()
