"""
Generate 20 synthetic cardio-oncology clinical reports in English with PHI
inserted at known positions. Produces .txt reports and matching .ann files
in brat standoff format for evaluation of the de-identification component.

Categories: PATIENT, DOCTOR, HOSPITAL, DATE, AGE, ID, PHONE, LOCATION, PROFESSION

Design principles:
  - Each report uses a template with realistic variation
  - Multiple PHI of each category per report (as in real clinical text)
  - PHI inserted at natural positions (start, mid-narrative, references)
  - Character offsets tracked exactly for .ann generation
"""

import json
import random
from pathlib import Path

# ─── PHI POOLS ────────────────────────────────────────────────────────────

PATIENTS = [
    "Michael Anderson", "Jennifer Martinez", "Robert Thompson", "Linda Chen",
    "James Wilson", "Patricia Rodriguez", "David Kim", "Barbara O'Connor",
    "Richard Nakamura", "Mary Fitzgerald", "Charles Silva", "Susan Cohen",
    "Thomas Reeves", "Karen Petrov", "Christopher Hayes", "Nancy Delacroix",
    "Daniel Okonkwo", "Sandra Lindqvist", "Paul Bernstein", "Margaret Zhao",
]

DOCTORS = [
    "Dr. Sarah Mitchell", "Dr. Andrew Patel", "Dr. Rachel Goldman",
    "Dr. Kevin O'Brien", "Dr. Emily Zhang", "Dr. Marcus Williams",
    "Dr. Lisa Bergstrom", "Dr. James Nakashima", "Dr. Priya Iyer",
    "Dr. Thomas McKenzie", "Dr. Anna Kowalski", "Dr. Benjamin Ross",
]

HOSPITALS = [
    "Massachusetts General Hospital", "Johns Hopkins Hospital",
    "Cleveland Clinic", "Mayo Clinic Rochester", "Memorial Sloan Kettering",
    "UCSF Medical Center", "Dana-Farber Cancer Institute",
    "MD Anderson Cancer Center", "Cedars-Sinai Medical Center",
    "NewYork-Presbyterian Hospital", "Northwestern Memorial Hospital",
    "Duke University Hospital",
]

LOCATIONS = [
    "Boston, MA", "Baltimore, MD", "Cleveland, OH", "Rochester, MN",
    "New York, NY", "San Francisco, CA", "Houston, TX", "Los Angeles, CA",
    "Chicago, IL", "Durham, NC", "Philadelphia, PA", "Seattle, WA",
]

PROFESSIONS = [
    "retired schoolteacher", "civil engineer", "software developer",
    "hairdresser", "airline pilot", "accountant", "florist",
    "construction worker", "librarian", "sales manager",
    "pharmacist", "electrician",
]

CANCERS = [
    ("HER2-positive breast cancer", "trastuzumab and pertuzumab"),
    ("diffuse large B-cell lymphoma", "R-CHOP (rituximab, cyclophosphamide, doxorubicin, vincristine, prednisone)"),
    ("acute myeloid leukemia", "idarubicin and cytarabine"),
    ("HER2-positive gastric adenocarcinoma", "trastuzumab combined with capecitabine"),
    ("multiple myeloma", "carfilzomib, lenalidomide, and dexamethasone"),
    ("Hodgkin lymphoma", "ABVD (doxorubicin, bleomycin, vinblastine, dacarbazine)"),
    ("triple-negative breast cancer", "doxorubicin followed by paclitaxel"),
    ("non-Hodgkin lymphoma", "R-CHOP followed by consolidation radiotherapy"),
    ("chronic myeloid leukemia", "imatinib mesylate"),
    ("HER2-positive breast cancer", "trastuzumab following anthracycline-based chemotherapy"),
    ("osteosarcoma", "high-dose methotrexate, doxorubicin, and cisplatin"),
    ("colorectal adenocarcinoma", "FOLFOX (5-fluorouracil, leucovorin, oxaliplatin)"),
    ("mantle cell lymphoma", "R-CHOP alternating with R-DHAP"),
    ("acute lymphoblastic leukemia", "hyper-CVAD protocol"),
    ("HER2-positive breast cancer", "adjuvant trastuzumab and paclitaxel"),
    ("gastric cancer", "epirubicin, oxaliplatin, and capecitabine"),
    ("ovarian carcinoma", "carboplatin and paclitaxel"),
    ("Ewing sarcoma", "VDC/IE regimen with doxorubicin"),
    ("HER2-positive breast cancer", "trastuzumab emtansine following prior anthracycline exposure"),
    ("diffuse large B-cell lymphoma", "R-CHOP with subsequent CAR-T cell therapy"),
]

# ─── DATE HELPERS ─────────────────────────────────────────────────────────

MONTH_NAMES = ["January", "February", "March", "April", "May", "June",
               "July", "August", "September", "October", "November", "December"]

def make_dates(base_year: int, seed: int) -> dict:
    rng = random.Random(seed)
    admission_month = rng.randint(1, 10)
    admission_day = rng.randint(1, 28)
    admission = f"{admission_month:02d}/{admission_day:02d}/{base_year}"
    admission_text = f"{MONTH_NAMES[admission_month-1]} {admission_day}, {base_year}"

    chemo_start_month = admission_month + rng.randint(1, 3)
    chemo_start = f"{chemo_start_month:02d}/{rng.randint(1,28):02d}/{base_year}"

    echo_month = min(admission_month + rng.randint(4, 8), 12)
    echo_date = f"{echo_month:02d}/{rng.randint(1,28):02d}/{base_year}"

    followup_year = base_year + 1
    followup_month = rng.randint(1, 12)
    followup = f"{MONTH_NAMES[followup_month-1]} {rng.randint(1,28)}, {followup_year}"

    dob_year = base_year - rng.randint(35, 78)
    dob = f"{rng.randint(1,12):02d}/{rng.randint(1,28):02d}/{dob_year}"

    return {
        "admission_slash": admission,       # "03/15/2023"
        "admission_text": admission_text,   # "March 15, 2023"
        "chemo_start": chemo_start,
        "echo_date": echo_date,
        "followup": followup,
        "dob": dob,
    }

# ─── PHONE / ID / MRN GENERATORS ──────────────────────────────────────────

def make_phone(seed: int) -> str:
    rng = random.Random(seed + 100)
    return f"({rng.randint(200,999)}) {rng.randint(200,999)}-{rng.randint(1000,9999)}"

def make_mrn(hospital: str, seed: int, base_year: int) -> str:
    rng = random.Random(seed + 200)
    prefixes = {
        "Massachusetts General Hospital": "MGH",
        "Johns Hopkins Hospital": "JHH",
        "Cleveland Clinic": "CC",
        "Mayo Clinic Rochester": "MCR",
        "Memorial Sloan Kettering": "MSK",
        "UCSF Medical Center": "UCSF",
        "Dana-Farber Cancer Institute": "DFCI",
        "MD Anderson Cancer Center": "MDACC",
        "Cedars-Sinai Medical Center": "CSMC",
        "NewYork-Presbyterian Hospital": "NYP",
        "Northwestern Memorial Hospital": "NWM",
        "Duke University Hospital": "DUH",
    }
    prefix = prefixes.get(hospital, "MRN")
    return f"{prefix}-{base_year}-{rng.randint(1000, 9999)}"

# ─── LVEF SCENARIOS ───────────────────────────────────────────────────────

def make_lvef_narrative(seed: int) -> tuple[str, str]:
    """Return (baseline, follow-up) LVEF narrative snippets."""
    rng = random.Random(seed + 300)
    scenario = rng.choice(["reduced", "borderline", "preserved"])
    if scenario == "reduced":
        base = rng.randint(58, 65)
        drop = rng.randint(12, 20)
        follow = base - drop
        return (
            f"a baseline left ventricular ejection fraction of {base}%",
            f"a follow-up LVEF of {follow}%, representing an absolute decline of {drop} percentage points",
        )
    elif scenario == "borderline":
        base = rng.randint(55, 60)
        drop = rng.randint(8, 11)
        follow = base - drop
        return (
            f"a preserved baseline LVEF of {base}%",
            f"a follow-up LVEF of {follow}%",
        )
    else:
        base = rng.randint(60, 68)
        change = rng.randint(-3, 3)
        follow = base + change
        return (
            f"a normal baseline LVEF of {base}%",
            f"a follow-up LVEF of {follow}%, within physiological variability",
        )

# ─── REPORT GENERATORS (multiple templates for variety) ───────────────────

TEMPLATES = [
    # Template 0 — referral letter style
    """Referral Report — Cardio-Oncology Service
{hospital}
{location}

Patient: {patient} (MRN: {mrn})
Date of Birth: {dob}
Age: {age}
Contact: {phone}
Occupation: {profession}
Referring Physician: {doctor_ref}
Consulting Cardiologist: {doctor_card}
Date of Assessment: {admission_text}

CLINICAL HISTORY

{patient} is a {age}-year-old {profession} who was diagnosed with {cancer_type} in {chemo_start}. The oncology team at {hospital} initiated treatment with {chemo_regimen}. Baseline cardiac assessment prior to therapy demonstrated {lvef_baseline}, and the patient was cleared for treatment by {doctor_card}.

CARDIAC EVALUATION

Follow-up transthoracic echocardiography performed on {echo_date} revealed {lvef_follow}. The patient reported mild exertional dyspnea, but no orthopnea or paroxysmal nocturnal dyspnea. Physical examination by {doctor_card} was unremarkable.

RECOMMENDATIONS

Continued surveillance every three months during active chemotherapy. Next follow-up scheduled for {followup}. Patient counseled on symptoms warranting immediate contact — phone {phone} is on file for scheduling.

Signed,
{doctor_card}, Cardio-Oncology Service
{hospital}
""",
    # Template 1 — discharge summary style
    """DISCHARGE SUMMARY
{hospital} — Cardiology Ward
{location}

Patient Name: {patient}
Medical Record Number: {mrn}
Date of Admission: {admission_slash}
Age at Admission: {age}
Contact Number: {phone}

Admitting Physician: {doctor_card}

HISTORY OF PRESENT ILLNESS

{patient}, a {age}-year-old {profession}, was admitted to {hospital} on {admission_text} with complaints of progressive fatigue and dyspnea on exertion. The patient has a history of {cancer_type}, diagnosed in {chemo_start}, currently under treatment with {chemo_regimen} under the care of {doctor_ref}.

DIAGNOSTIC STUDIES

Echocardiography on {echo_date} demonstrated {lvef_follow}, compared to {lvef_baseline} at baseline. Cardiac biomarkers were mildly elevated. Electrocardiogram showed sinus rhythm without acute changes.

ASSESSMENT AND PLAN

Findings are consistent with chemotherapy-related cardiac dysfunction. Recommend initiation of cardioprotective therapy and close outpatient follow-up with {doctor_card}. Follow-up appointment scheduled for {followup}. Patient discharged home; contact {phone} for questions.
""",
    # Template 2 — consult note style
    """CARDIO-ONCOLOGY CONSULTATION NOTE
{hospital}, {location}
MRN {mrn} | DOB {dob} | Contact: {phone}

Patient: {patient}
Age: {age}
Occupation: {profession}

Requested by: {doctor_ref}
Performed by: {doctor_card}
Date: {admission_text}

REASON FOR CONSULTATION

Evaluation of cardiac function in a {age}-year-old {profession} currently receiving {chemo_regimen} for {cancer_type}. Treatment was initiated in {chemo_start}.

RELEVANT HISTORY AND EXAMINATION

Prior to chemotherapy, echocardiography by {doctor_card} at {hospital} documented {lvef_baseline}. The patient has tolerated therapy well until recent onset of exertional symptoms. Physical examination today revealed mild jugular venous distension and bibasilar crackles on auscultation.

RESULTS

Repeat transthoracic echocardiography on {echo_date} showed {lvef_follow}. Troponin I was within normal limits.

IMPRESSION AND RECOMMENDATIONS

Early evidence of cancer therapy-related cardiac dysfunction. Recommend addition of an ACE inhibitor and beta-blocker, with echocardiographic reassessment in three months. Return visit arranged for {followup}. {doctor_ref} has been notified of these recommendations by phone at {phone}.
""",
    # Template 3 — brief follow-up note
    """FOLLOW-UP NOTE — Cardio-Oncology Clinic
{hospital}
Address of Service: {location}

Patient: {patient}, {age} years old
MRN: {mrn}
Date of Visit: {admission_text}
Reachable at: {phone}

{patient} is a {age}-year-old {profession} previously evaluated by {doctor_card} for cardiac monitoring during treatment of {cancer_type}. The patient completed cycle 4 of {chemo_regimen} on {chemo_start} under the direction of {doctor_ref}.

Interval echocardiography on {echo_date} shows {lvef_follow}. This is a change from the pre-treatment study which demonstrated {lvef_baseline}. The patient remains asymptomatic and is functioning at their baseline occupational level.

Continue current cardioprotective regimen. Next echocardiogram and clinic visit scheduled for {followup}.

Reviewed and signed by {doctor_card}, {hospital}.
""",
    # Template 4 — inpatient progress note style
    """PROGRESS NOTE
{hospital}
Location: {location}
Date: {admission_slash}

Patient Identification: {patient}, DOB {dob}, MRN {mrn}
Age: {age}    Occupation: {profession}
Emergency Contact Phone: {phone}

Attending: {doctor_card}
Oncology Attending: {doctor_ref}

SUBJECTIVE

{patient} is a {age}-year-old {profession} on cycle 3 of {chemo_regimen} for {cancer_type}. Reports increasing dyspnea over the past week and one episode of near-syncope yesterday evening.

OBJECTIVE

Vital signs stable. Cardiac auscultation reveals a soft S3 gallop. Echocardiogram performed today, {echo_date}, demonstrates {lvef_follow}, a decrease from the baseline of {lvef_baseline} obtained prior to initiation of chemotherapy in {chemo_start}.

ASSESSMENT

Cancer therapy-related cardiac dysfunction, meeting criteria per the 2014 imaging consensus. Discussed with {doctor_ref} at {hospital}.

PLAN

Initiate low-dose carvedilol and lisinopril. Cardio-oncology follow-up on {followup}. Patient's home contact remains {phone}.

{doctor_card}
""",
]

# ─── ORCHESTRATOR ─────────────────────────────────────────────────────────

def generate_report(seed: int) -> tuple[str, list[dict]]:
    """
    Generate a single report and its PHI annotations.
    Returns (report_text, list_of_annotations).
    Each annotation is a dict with keys: category, text, start, end.
    """
    rng = random.Random(seed)

    # Choose the elements
    patient = rng.choice(PATIENTS)
    age = str(rng.randint(28, 82))
    doctor_card = rng.choice(DOCTORS)
    remaining_docs = [d for d in DOCTORS if d != doctor_card]
    doctor_ref = rng.choice(remaining_docs)
    hospital = rng.choice(HOSPITALS)
    location = rng.choice(LOCATIONS)
    profession = rng.choice(PROFESSIONS)
    cancer_type, chemo_regimen = rng.choice(CANCERS)

    base_year = rng.choice([2022, 2023, 2024])
    dates = make_dates(base_year, seed)
    phone = make_phone(seed)
    mrn = make_mrn(hospital, seed, base_year)

    lvef_baseline, lvef_follow = make_lvef_narrative(seed)

    template = TEMPLATES[seed % len(TEMPLATES)]

    # Fill the template — but track where each PHI ends up.
    # Approach: keep the raw dict, do the format, then locate each PHI by
    # scanning the finished text. Simple and robust.
    filled_text = template.format(
        patient=patient,
        age=age,
        doctor_card=doctor_card,
        doctor_ref=doctor_ref,
        hospital=hospital,
        location=location,
        profession=profession,
        cancer_type=cancer_type,
        chemo_regimen=chemo_regimen,
        admission_slash=dates["admission_slash"],
        admission_text=dates["admission_text"],
        chemo_start=dates["chemo_start"],
        echo_date=dates["echo_date"],
        followup=dates["followup"],
        dob=dates["dob"],
        phone=phone,
        mrn=mrn,
        lvef_baseline=lvef_baseline,
        lvef_follow=lvef_follow,
    )

    # Build annotation set: category, string to find, and how many occurrences
    # to annotate (all of them). Only the substrings that are genuinely PHI
    # are annotated — not the "age" reused inside phrases like "3-year-old"
    # (we annotate the age token itself only).
    phi_targets = [
        ("PATIENT",    patient),
        ("DOCTOR",     doctor_card),
        ("DOCTOR",     doctor_ref),
        ("HOSPITAL",   hospital),
        ("LOCATION",   location),
        ("PROFESSION", profession),
        ("DATE",       dates["admission_slash"]),
        ("DATE",       dates["admission_text"]),
        ("DATE",       dates["chemo_start"]),
        ("DATE",       dates["echo_date"]),
        ("DATE",       dates["followup"]),
        ("DATE",       dates["dob"]),
        ("PHONE",      phone),
        ("ID",         mrn),
    ]

    # Collect all occurrences of each target as (start, end, category, text)
    annotations = []
    for category, target in phi_targets:
        start = 0
        while True:
            pos = filled_text.find(target, start)
            if pos == -1:
                break
            annotations.append({
                "category": category,
                "text":     target,
                "start":    pos,
                "end":      pos + len(target),
            })
            start = pos + len(target)

    # AGE is separate — we want the standalone number, not embedded in words.
    # Search for the age with a leading space and trailing space or "-year-old"
    # or comma.
    import re
    for m in re.finditer(rf'(?<=[\s(]){re.escape(age)}(?=[-\s,)]|-year)', filled_text):
        annotations.append({
            "category": "AGE",
            "text":     age,
            "start":    m.start(),
            "end":      m.end(),
        })

    # Sort by start position
    annotations.sort(key=lambda a: (a["start"], a["end"]))

    # De-duplicate exact overlaps (paranoia — shouldn't happen with the design)
    unique = []
    seen = set()
    for a in annotations:
        key = (a["start"], a["end"], a["category"])
        if key not in seen:
            seen.add(key)
            unique.append(a)

    return filled_text, unique


def write_brat_ann(annotations: list[dict], path: Path) -> None:
    """Write annotations in brat standoff format."""
    with path.open("w", encoding="utf-8") as f:
        for i, a in enumerate(annotations, 1):
            # brat format: T<id>\t<TYPE> <start> <end>\t<text>
            # text must be on a single line — collapse newlines if any
            text = a["text"].replace("\n", " ")
            f.write(f"T{i}\t{a['category']} {a['start']} {a['end']}\t{text}\n")


def main():
    out_dir = Path("/home/claude/deid_eval")
    reports_dir = out_dir / "reports"
    gold_dir = out_dir / "gold"
    reports_dir.mkdir(parents=True, exist_ok=True)
    gold_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for i in range(1, 21):
        seed = 1000 + i
        text, annotations = generate_report(seed)

        report_id = f"report_{i:02d}"
        (reports_dir / f"{report_id}.txt").write_text(text, encoding="utf-8")
        write_brat_ann(annotations, gold_dir / f"{report_id}.ann")

        # Also drop the .ann next to the .txt (brat convention) for tools
        # that expect them together
        write_brat_ann(annotations, reports_dir / f"{report_id}.ann")

        # Summary line
        cat_counts = {}
        for a in annotations:
            cat_counts[a["category"]] = cat_counts.get(a["category"], 0) + 1
        summary.append({
            "id":          report_id,
            "n_chars":     len(text),
            "n_phi_total": len(annotations),
            "by_category": cat_counts,
        })

    # Aggregate stats
    print(f"Generated {len(summary)} reports")
    print()
    print(f"{'Report':12} {'Chars':>6} {'PHI':>4}  Breakdown")
    for s in summary:
        breakdown = " ".join(f"{k}={v}" for k, v in sorted(s['by_category'].items()))
        print(f"  {s['id']:10} {s['n_chars']:6} {s['n_phi_total']:4}  {breakdown}")

    total_phi = sum(s["n_phi_total"] for s in summary)
    total_by_cat = {}
    for s in summary:
        for k, v in s["by_category"].items():
            total_by_cat[k] = total_by_cat.get(k, 0) + v
    print()
    print(f"Total PHI annotations: {total_phi}")
    print("By category:")
    for k, v in sorted(total_by_cat.items(), key=lambda kv: -kv[1]):
        print(f"  {k:12} {v}")

    # Write summary JSON
    (out_dir / "summary.json").write_text(json.dumps({
        "n_reports": len(summary),
        "total_phi_annotations": total_phi,
        "by_category":           total_by_cat,
        "per_report":            summary,
    }, indent=2))


if __name__ == "__main__":
    main()
