"""
generate_gold_standard_re.py
-----------------------------
Generates 100 synthetic cardio-oncology clinical reports with manually
defined relation annotations and automatically computed character offsets.

Each report is a short clinical narrative containing 2-6 annotated relations
from the cardio-oncology relation taxonomy.

Usage:
    python generate_gold_standard_re.py --output gold_standard_re.json
"""

import json
import argparse
import random
from pathlib import Path


# ═══════════════════════════════════════════════════════════════════════════
# TEMPLATES: Each template is a (text, relations) pair.
# Relations use placeholder markers {{HEAD}} and {{TAIL}} which are
# resolved against the actual text to compute character offsets.
# ═══════════════════════════════════════════════════════════════════════════

def _build_documents():
    """
    Build 100 clinical documents with pre-defined relations.
    Each relation stores entity text, entity type, and relation type.
    Offsets are computed automatically from the text.
    """
    docs = []

    # --- Helper to find entity offsets in text ---
    def _find(text, entity_text, start_from=0):
        # 1. Exact match from start_from
        idx = text.find(entity_text, start_from)
        if idx >= 0:
            return idx, idx + len(entity_text)
        # 2. Exact match from beginning
        idx = text.find(entity_text)
        if idx >= 0:
            return idx, idx + len(entity_text)
        # 3. Case-insensitive from start_from
        lower = text.lower()
        idx = lower.find(entity_text.lower(), start_from)
        if idx >= 0:
            return idx, idx + len(entity_text)
        # 4. Case-insensitive from beginning
        idx = lower.find(entity_text.lower())
        if idx >= 0:
            return idx, idx + len(entity_text)
        raise ValueError(f"Entity '{entity_text}' not found in text")

    def _make_rel(text, head_text, head_type, tail_text, tail_type, rel_type, head_start=0, tail_start=0):
        hs, he = _find(text, head_text, head_start)
        ts, te = _find(text, tail_text, tail_start)
        # Use actual text from document to preserve original casing
        actual_head = text[hs:he]
        actual_tail = text[ts:te]
        return {
            "head": {"text": actual_head, "type": head_type, "start": hs, "end": he},
            "tail": {"text": actual_tail, "type": tail_type, "start": ts, "end": te},
            "relation": rel_type,
        }

    # ──────────────────────────────────────────────────────────────────────
    # DOCUMENT 1-10: Doxorubicin cardiotoxicity variants
    # ──────────────────────────────────────────────────────────────────────

    t = "Patient with breast cancer treated with doxorubicin. Echocardiogram reveals left ventricular ejection fraction of 35%. Heart failure was diagnosed, likely caused by doxorubicin. Metoprolol was prescribed to treat heart failure."
    docs.append({"doc_id": "report_001", "text": t, "relations": [
        _make_rel(t, "doxorubicin", "MEDICATION", "heart failure", "DIAGNOSIS", "CAUSES", head_start=0, tail_start=100),
        _make_rel(t, "Echocardiogram", "EXAM", "left ventricular ejection fraction", "FINDING", "REVEALS"),
        _make_rel(t, "Metoprolol", "MEDICATION", "heart failure", "DIAGNOSIS", "TREATS", head_start=150),
    ]})

    t = "A 58-year-old woman with ovarian cancer received cisplatin and doxorubicin. Follow-up echocardiography showed reduced ejection fraction. Doxorubicin is known to cause cardiotoxicity. Enalapril was started to treat ventricular dysfunction."
    docs.append({"doc_id": "report_002", "text": t, "relations": [
        _make_rel(t, "doxorubicin", "MEDICATION", "cardiotoxicity", "CARDIOTOXICITY", "CAUSES", head_start=50),
        _make_rel(t, "echocardiography", "EXAM", "reduced ejection fraction", "FINDING", "REVEALS"),
        _make_rel(t, "Enalapril", "MEDICATION", "ventricular dysfunction", "DIAGNOSIS", "TREATS"),
    ]})

    t = "Patient diagnosed with non-Hodgkin lymphoma and treated with cyclophosphamide. Cardiac MRI reveals mild pericardial effusion. Cyclophosphamide increases risk of cardiac complications. Troponin I levels elevated at 0.5 ng/mL."
    docs.append({"doc_id": "report_003", "text": t, "relations": [
        _make_rel(t, "Cardiac MRI", "EXAM", "mild pericardial effusion", "FINDING", "REVEALS"),
        _make_rel(t, "cyclophosphamide", "MEDICATION", "cardiac complications", "DIAGNOSIS", "INCREASES", head_start=60),
        _make_rel(t, "Troponin I", "EXAM", "elevated", "FINDING", "INDICATES"),
    ]})

    t = "Patient with lung cancer stage IIIB treated with paclitaxel. Electrocardiogram reveals QT prolongation. Paclitaxel is associated with cardiac arrhythmias. Amiodarone was prescribed to treat arrhythmia."
    docs.append({"doc_id": "report_004", "text": t, "relations": [
        _make_rel(t, "Electrocardiogram", "EXAM", "QT prolongation", "FINDING", "REVEALS"),
        _make_rel(t, "paclitaxel", "MEDICATION", "cardiac arrhythmias", "DIAGNOSIS", "ASSOCIATED_WITH", head_start=50),
        _make_rel(t, "Amiodarone", "MEDICATION", "arrhythmia", "DIAGNOSIS", "TREATS"),
    ]})

    t = "A 65-year-old male with colon cancer received 5-fluorouracil. Echocardiogram reveals coronary vasospasm. 5-fluorouracil causes coronary vasospasm. Nitroglycerin was administered to treat vasospasm."
    docs.append({"doc_id": "report_005", "text": t, "relations": [
        _make_rel(t, "Echocardiogram", "EXAM", "coronary vasospasm", "FINDING", "REVEALS", tail_start=70),
        _make_rel(t, "5-fluorouracil", "MEDICATION", "coronary vasospasm", "DIAGNOSIS", "CAUSES", head_start=70, tail_start=100),
        _make_rel(t, "Nitroglycerin", "MEDICATION", "vasospasm", "DIAGNOSIS", "TREATS"),
    ]})

    t = "Patient with metastatic melanoma treated with ipilimumab. Troponin levels indicate myocarditis. Ipilimumab causes immune-mediated myocarditis. Corticosteroids were given to treat myocarditis."
    docs.append({"doc_id": "report_006", "text": t, "relations": [
        _make_rel(t, "Troponin", "EXAM", "myocarditis", "DIAGNOSIS", "INDICATES", tail_start=60),
        _make_rel(t, "ipilimumab", "MEDICATION", "immune-mediated myocarditis", "DIAGNOSIS", "CAUSES", head_start=40),
        _make_rel(t, "Corticosteroids", "MEDICATION", "myocarditis", "DIAGNOSIS", "TREATS", tail_start=150),
    ]})

    t = "A 72-year-old patient with multiple myeloma received carfilzomib. Blood pressure monitoring reveals hypertension. Carfilzomib increases risk of hypertension. Amlodipine was prescribed to treat hypertension."
    docs.append({"doc_id": "report_007", "text": t, "relations": [
        _make_rel(t, "Blood pressure monitoring", "EXAM", "hypertension", "DIAGNOSIS", "REVEALS", tail_start=80),
        _make_rel(t, "carfilzomib", "MEDICATION", "hypertension", "DIAGNOSIS", "INCREASES", head_start=50, tail_start=130),
        _make_rel(t, "Amlodipine", "MEDICATION", "hypertension", "DIAGNOSIS", "TREATS", tail_start=170),
    ]})

    t = "Patient with chronic myeloid leukemia on dasatinib therapy. Chest X-ray reveals pleural effusion. Dasatinib is associated with pleural effusion. Furosemide was used to treat fluid retention."
    docs.append({"doc_id": "report_008", "text": t, "relations": [
        _make_rel(t, "Chest X-ray", "EXAM", "pleural effusion", "FINDING", "REVEALS", tail_start=60),
        _make_rel(t, "dasatinib", "MEDICATION", "pleural effusion", "DIAGNOSIS", "ASSOCIATED_WITH", head_start=40, tail_start=100),
        _make_rel(t, "Furosemide", "MEDICATION", "fluid retention", "DIAGNOSIS", "TREATS"),
    ]})

    t = "A 55-year-old woman with breast cancer treated with trastuzumab. Echocardiogram reveals left ventricular dysfunction. Trastuzumab causes cardiotoxicity. Carvedilol was started to treat left ventricular dysfunction."
    docs.append({"doc_id": "report_009", "text": t, "relations": [
        _make_rel(t, "Echocardiogram", "EXAM", "left ventricular dysfunction", "FINDING", "REVEALS"),
        _make_rel(t, "trastuzumab", "MEDICATION", "cardiotoxicity", "CARDIOTOXICITY", "CAUSES", head_start=50),
        _make_rel(t, "Carvedilol", "MEDICATION", "left ventricular dysfunction", "DIAGNOSIS", "TREATS"),
    ]})

    t = "Patient with renal cell carcinoma on sunitinib. Echocardiogram reveals reduced ejection fraction of 40%. Sunitinib increases risk of heart failure. Ramipril was prescribed to treat cardiac dysfunction."
    docs.append({"doc_id": "report_010", "text": t, "relations": [
        _make_rel(t, "Echocardiogram", "EXAM", "reduced ejection fraction", "FINDING", "REVEALS"),
        _make_rel(t, "sunitinib", "MEDICATION", "heart failure", "DIAGNOSIS", "INCREASES", head_start=40),
        _make_rel(t, "Ramipril", "MEDICATION", "cardiac dysfunction", "DIAGNOSIS", "TREATS"),
    ]})

    # ──────────────────────────────────────────────────────────────────────
    # DOCUMENT 11-20: Various chemotherapy agents
    # ──────────────────────────────────────────────────────────────────────

    t = "Patient with Hodgkin lymphoma treated with bleomycin. Pulmonary function test reveals reduced lung capacity. Bleomycin causes pulmonary toxicity. Prednisolone was prescribed to treat inflammation."
    docs.append({"doc_id": "report_011", "text": t, "relations": [
        _make_rel(t, "Pulmonary function test", "EXAM", "reduced lung capacity", "FINDING", "REVEALS"),
        _make_rel(t, "bleomycin", "MEDICATION", "pulmonary toxicity", "DIAGNOSIS", "CAUSES", head_start=40),
        _make_rel(t, "Prednisolone", "MEDICATION", "inflammation", "DIAGNOSIS", "TREATS"),
    ]})

    t = "A 60-year-old man with prostate cancer received docetaxel. ECG reveals sinus tachycardia. Docetaxel is associated with cardiac conduction abnormalities. Bisoprolol was started to treat tachycardia."
    docs.append({"doc_id": "report_012", "text": t, "relations": [
        _make_rel(t, "ECG", "EXAM", "sinus tachycardia", "FINDING", "REVEALS"),
        _make_rel(t, "docetaxel", "MEDICATION", "cardiac conduction abnormalities", "DIAGNOSIS", "ASSOCIATED_WITH", head_start=50),
        _make_rel(t, "Bisoprolol", "MEDICATION", "tachycardia", "DIAGNOSIS", "TREATS"),
    ]})

    t = "Patient with gastric cancer treated with capecitabine. Angiography reveals coronary artery spasm. Capecitabine causes angina pectoris. Isosorbide dinitrate was used to treat angina."
    docs.append({"doc_id": "report_013", "text": t, "relations": [
        _make_rel(t, "Angiography", "EXAM", "coronary artery spasm", "FINDING", "REVEALS"),
        _make_rel(t, "capecitabine", "MEDICATION", "angina pectoris", "DIAGNOSIS", "CAUSES", head_start=30),
        _make_rel(t, "Isosorbide dinitrate", "MEDICATION", "angina", "DIAGNOSIS", "TREATS"),
    ]})

    t = "A 48-year-old woman with acute lymphoblastic leukemia received imatinib. Echocardiogram reveals normal cardiac function. Imatinib is associated with peripheral edema. Spironolactone was prescribed to treat edema."
    docs.append({"doc_id": "report_014", "text": t, "relations": [
        _make_rel(t, "Echocardiogram", "EXAM", "normal cardiac function", "FINDING", "REVEALS"),
        _make_rel(t, "imatinib", "MEDICATION", "peripheral edema", "DIAGNOSIS", "ASSOCIATED_WITH", head_start=60),
        _make_rel(t, "Spironolactone", "MEDICATION", "edema", "DIAGNOSIS", "TREATS"),
    ]})

    t = "Patient with testicular cancer treated with etoposide. Holter monitoring reveals ventricular ectopy. Etoposide increases risk of cardiac arrhythmia. Lidocaine was administered to treat ventricular ectopy."
    docs.append({"doc_id": "report_015", "text": t, "relations": [
        _make_rel(t, "Holter monitoring", "EXAM", "ventricular ectopy", "FINDING", "REVEALS", tail_start=60),
        _make_rel(t, "etoposide", "MEDICATION", "cardiac arrhythmia", "DIAGNOSIS", "INCREASES", head_start=40),
        _make_rel(t, "Lidocaine", "MEDICATION", "ventricular ectopy", "DIAGNOSIS", "TREATS", tail_start=150),
    ]})

    t = "A 70-year-old patient with pancreatic cancer received gemcitabine. Chest CT reveals pulmonary embolism. Gemcitabine is associated with thromboembolic events. Enoxaparin was started to treat pulmonary embolism."
    docs.append({"doc_id": "report_016", "text": t, "relations": [
        _make_rel(t, "Chest CT", "EXAM", "pulmonary embolism", "FINDING", "REVEALS", tail_start=70),
        _make_rel(t, "gemcitabine", "MEDICATION", "thromboembolic events", "DIAGNOSIS", "ASSOCIATED_WITH", head_start=55),
        _make_rel(t, "Enoxaparin", "MEDICATION", "pulmonary embolism", "DIAGNOSIS", "TREATS", tail_start=160),
    ]})

    t = "Patient with thyroid cancer on lenvatinib. Blood pressure measurement reveals grade 3 hypertension. Lenvatinib causes hypertension. Nifedipine was prescribed to treat hypertension."
    docs.append({"doc_id": "report_017", "text": t, "relations": [
        _make_rel(t, "Blood pressure measurement", "EXAM", "grade 3 hypertension", "FINDING", "REVEALS"),
        _make_rel(t, "lenvatinib", "MEDICATION", "hypertension", "DIAGNOSIS", "CAUSES", head_start=30, tail_start=130),
        _make_rel(t, "Nifedipine", "MEDICATION", "hypertension", "DIAGNOSIS", "TREATS", tail_start=150),
    ]})

    t = "A 63-year-old female with cervical cancer received bevacizumab. Echocardiogram reveals preserved ejection fraction. Bevacizumab increases risk of thromboembolism. Aspirin was started to reduce thrombotic risk."
    docs.append({"doc_id": "report_018", "text": t, "relations": [
        _make_rel(t, "Echocardiogram", "EXAM", "preserved ejection fraction", "FINDING", "REVEALS"),
        _make_rel(t, "bevacizumab", "MEDICATION", "thromboembolism", "DIAGNOSIS", "INCREASES", head_start=50),
        _make_rel(t, "Aspirin", "MEDICATION", "thrombotic risk", "DIAGNOSIS", "REDUCES"),
    ]})

    t = "Patient with hepatocellular carcinoma treated with sorafenib. ECG monitoring reveals QT interval prolongation. Sorafenib is associated with cardiac ischemia. Atenolol was used to treat cardiac symptoms."
    docs.append({"doc_id": "report_019", "text": t, "relations": [
        _make_rel(t, "ECG monitoring", "EXAM", "QT interval prolongation", "FINDING", "REVEALS"),
        _make_rel(t, "sorafenib", "MEDICATION", "cardiac ischemia", "DIAGNOSIS", "ASSOCIATED_WITH", head_start=45),
        _make_rel(t, "Atenolol", "MEDICATION", "cardiac symptoms", "DIAGNOSIS", "TREATS"),
    ]})

    t = "A 52-year-old woman with breast cancer received pertuzumab. Cardiac MRI reveals myocardial fibrosis. Pertuzumab causes left ventricular dysfunction. Sacubitril was prescribed to treat heart failure."
    docs.append({"doc_id": "report_020", "text": t, "relations": [
        _make_rel(t, "Cardiac MRI", "EXAM", "myocardial fibrosis", "FINDING", "REVEALS"),
        _make_rel(t, "pertuzumab", "MEDICATION", "left ventricular dysfunction", "DIAGNOSIS", "CAUSES", head_start=45),
        _make_rel(t, "Sacubitril", "MEDICATION", "heart failure", "DIAGNOSIS", "TREATS"),
    ]})

    # ──────────────────────────────────────────────────────────────────────
    # DOCUMENT 21-30: Complex multi-relation scenarios
    # ──────────────────────────────────────────────────────────────────────

    t = "Patient with breast cancer treated with doxorubicin and trastuzumab. Doxorubicin causes cardiotoxicity. Trastuzumab increases risk of heart failure. Echocardiogram reveals reduced ejection fraction. Carvedilol was prescribed to treat heart failure."
    docs.append({"doc_id": "report_021", "text": t, "relations": [
        _make_rel(t, "doxorubicin", "MEDICATION", "cardiotoxicity", "CARDIOTOXICITY", "CAUSES", head_start=35),
        _make_rel(t, "trastuzumab", "MEDICATION", "heart failure", "DIAGNOSIS", "INCREASES", head_start=51, tail_start=100),
        _make_rel(t, "Echocardiogram", "EXAM", "reduced ejection fraction", "FINDING", "REVEALS"),
        _make_rel(t, "Carvedilol", "MEDICATION", "heart failure", "DIAGNOSIS", "TREATS", tail_start=180),
    ]})

    t = "A 67-year-old man with colorectal cancer received oxaliplatin. Nerve conduction study reveals peripheral neuropathy. Oxaliplatin causes peripheral neuropathy. Gabapentin was used to treat neuropathic pain. BNP levels indicate cardiac stress."
    docs.append({"doc_id": "report_022", "text": t, "relations": [
        _make_rel(t, "Nerve conduction study", "EXAM", "peripheral neuropathy", "FINDING", "REVEALS", tail_start=80),
        _make_rel(t, "oxaliplatin", "MEDICATION", "peripheral neuropathy", "DIAGNOSIS", "CAUSES", head_start=50, tail_start=130),
        _make_rel(t, "Gabapentin", "MEDICATION", "neuropathic pain", "DIAGNOSIS", "TREATS"),
        _make_rel(t, "BNP levels", "EXAM", "cardiac stress", "FINDING", "INDICATES"),
    ]})

    t = "Patient with gastric cancer treated with ramucirumab. Ramucirumab causes hypertension. Blood pressure monitoring reveals elevated blood pressure. Losartan was prescribed to treat hypertension. Ramucirumab increases risk of hemorrhage."
    docs.append({"doc_id": "report_023", "text": t, "relations": [
        _make_rel(t, "ramucirumab", "MEDICATION", "hypertension", "DIAGNOSIS", "CAUSES", head_start=35, tail_start=50),
        _make_rel(t, "Blood pressure monitoring", "EXAM", "elevated blood pressure", "FINDING", "REVEALS"),
        _make_rel(t, "Losartan", "MEDICATION", "hypertension", "DIAGNOSIS", "TREATS", tail_start=140),
        _make_rel(t, "ramucirumab", "MEDICATION", "hemorrhage", "DIAGNOSIS", "INCREASES", head_start=35),
    ]})

    t = "A 45-year-old patient with sarcoma treated with ifosfamide. Urinalysis reveals hematuria. Ifosfamide causes hemorrhagic cystitis. Mesna was given to reduce bladder toxicity. ECG shows normal sinus rhythm."
    docs.append({"doc_id": "report_024", "text": t, "relations": [
        _make_rel(t, "Urinalysis", "EXAM", "hematuria", "FINDING", "REVEALS"),
        _make_rel(t, "ifosfamide", "MEDICATION", "hemorrhagic cystitis", "DIAGNOSIS", "CAUSES", head_start=40),
        _make_rel(t, "Mesna", "MEDICATION", "bladder toxicity", "DIAGNOSIS", "REDUCES"),
    ]})

    t = "Patient with ovarian cancer received carboplatin. Complete blood count reveals thrombocytopenia. Carboplatin causes myelosuppression. Filgrastim was administered to treat neutropenia. Platelet transfusion was given to treat thrombocytopenia."
    docs.append({"doc_id": "report_025", "text": t, "relations": [
        _make_rel(t, "Complete blood count", "EXAM", "thrombocytopenia", "FINDING", "REVEALS", tail_start=50),
        _make_rel(t, "carboplatin", "MEDICATION", "myelosuppression", "DIAGNOSIS", "CAUSES", head_start=35),
        _make_rel(t, "Filgrastim", "MEDICATION", "neutropenia", "DIAGNOSIS", "TREATS"),
    ]})

    t = "A 59-year-old woman with endometrial cancer treated with doxorubicin. Troponin T levels indicate myocardial injury. Doxorubicin causes cardiomyopathy. Lisinopril was started to treat cardiomyopathy. NT-proBNP indicates heart failure."
    docs.append({"doc_id": "report_026", "text": t, "relations": [
        _make_rel(t, "Troponin T", "EXAM", "myocardial injury", "FINDING", "INDICATES"),
        _make_rel(t, "doxorubicin", "MEDICATION", "cardiomyopathy", "DIAGNOSIS", "CAUSES", head_start=55, tail_start=120),
        _make_rel(t, "Lisinopril", "MEDICATION", "cardiomyopathy", "DIAGNOSIS", "TREATS", tail_start=160),
        _make_rel(t, "NT-proBNP", "EXAM", "heart failure", "DIAGNOSIS", "INDICATES"),
    ]})

    t = "Patient with non-small cell lung cancer on pembrolizumab. Cardiac MRI reveals acute myocarditis. Pembrolizumab causes immune-related myocarditis. High-dose methylprednisolone was given to treat myocarditis."
    docs.append({"doc_id": "report_027", "text": t, "relations": [
        _make_rel(t, "Cardiac MRI", "EXAM", "acute myocarditis", "FINDING", "REVEALS"),
        _make_rel(t, "pembrolizumab", "MEDICATION", "immune-related myocarditis", "DIAGNOSIS", "CAUSES", head_start=40),
        _make_rel(t, "methylprednisolone", "MEDICATION", "myocarditis", "DIAGNOSIS", "TREATS", tail_start=170),
    ]})

    t = "A 71-year-old man with bladder cancer received cisplatin. Audiometry reveals sensorineural hearing loss. Cisplatin causes ototoxicity. Cisplatin is associated with nephrotoxicity. Mannitol was used to reduce renal toxicity."
    docs.append({"doc_id": "report_028", "text": t, "relations": [
        _make_rel(t, "Audiometry", "EXAM", "sensorineural hearing loss", "FINDING", "REVEALS"),
        _make_rel(t, "cisplatin", "MEDICATION", "ototoxicity", "DIAGNOSIS", "CAUSES", head_start=50),
        _make_rel(t, "cisplatin", "MEDICATION", "nephrotoxicity", "DIAGNOSIS", "ASSOCIATED_WITH", head_start=50),
        _make_rel(t, "Mannitol", "MEDICATION", "renal toxicity", "DIAGNOSIS", "REDUCES"),
    ]})

    t = "Patient with chronic lymphocytic leukemia on ibrutinib. ECG reveals atrial fibrillation. Ibrutinib increases risk of atrial fibrillation. Rivaroxaban was prescribed to reduce stroke risk. Metoprolol was started to treat atrial fibrillation."
    docs.append({"doc_id": "report_029", "text": t, "relations": [
        _make_rel(t, "ECG", "EXAM", "atrial fibrillation", "FINDING", "REVEALS", tail_start=55),
        _make_rel(t, "ibrutinib", "MEDICATION", "atrial fibrillation", "DIAGNOSIS", "INCREASES", head_start=40, tail_start=100),
        _make_rel(t, "Rivaroxaban", "MEDICATION", "stroke risk", "DIAGNOSIS", "REDUCES"),
        _make_rel(t, "Metoprolol", "MEDICATION", "atrial fibrillation", "DIAGNOSIS", "TREATS", tail_start=185),
    ]})

    t = "A 50-year-old patient with diffuse large B-cell lymphoma received rituximab plus CHOP. Echocardiogram reveals preserved left ventricular function. Doxorubicin causes dose-dependent cardiotoxicity. Dexrazoxane was given to reduce cardiotoxicity risk."
    docs.append({"doc_id": "report_030", "text": t, "relations": [
        _make_rel(t, "Echocardiogram", "EXAM", "preserved left ventricular function", "FINDING", "REVEALS"),
        _make_rel(t, "Doxorubicin", "MEDICATION", "dose-dependent cardiotoxicity", "CARDIOTOXICITY", "CAUSES"),
        _make_rel(t, "Dexrazoxane", "MEDICATION", "cardiotoxicity risk", "CARDIOTOXICITY", "REDUCES"),
    ]})

    # ──────────────────────────────────────────────────────────────────────
    # DOCUMENTS 31-50: More relation types and clinical scenarios
    # ──────────────────────────────────────────────────────────────────────

    templates_31_50 = [
        ("Patient with glioblastoma treated with temozolomide. Complete blood count reveals pancytopenia. Temozolomide causes bone marrow suppression.",
         [("Complete blood count", "EXAM", "pancytopenia", "FINDING", "REVEALS"),
          ("temozolomide", "MEDICATION", "bone marrow suppression", "DIAGNOSIS", "CAUSES")]),

        ("A 66-year-old woman with breast cancer on tamoxifen. Ultrasound reveals endometrial thickening. Tamoxifen increases risk of endometrial cancer. Tamoxifen treats breast cancer.",
         [("Ultrasound", "EXAM", "endometrial thickening", "FINDING", "REVEALS"),
          ("tamoxifen", "MEDICATION", "endometrial cancer", "DIAGNOSIS", "INCREASES"),
          ("Tamoxifen", "MEDICATION", "breast cancer", "DIAGNOSIS", "TREATS")]),

        ("Patient with acute promyelocytic leukemia on arsenic trioxide. ECG reveals QT prolongation. Arsenic trioxide causes QT prolongation. Magnesium supplementation was given to reduce arrhythmia risk.",
         [("ECG", "EXAM", "QT prolongation", "FINDING", "REVEALS", 0, 60),
          ("arsenic trioxide", "MEDICATION", "QT prolongation", "DIAGNOSIS", "CAUSES", 50, 100),
          ("Magnesium supplementation", "MEDICATION", "arrhythmia risk", "DIAGNOSIS", "REDUCES")]),

        ("A 74-year-old man with prostate cancer received enzalutamide. Blood pressure monitoring reveals systolic hypertension. Enzalutamide is associated with cardiovascular events. Lisinopril treats hypertension.",
         [("Blood pressure monitoring", "EXAM", "systolic hypertension", "FINDING", "REVEALS"),
          ("enzalutamide", "MEDICATION", "cardiovascular events", "DIAGNOSIS", "ASSOCIATED_WITH"),
          ("Lisinopril", "MEDICATION", "hypertension", "DIAGNOSIS", "TREATS")]),

        ("Patient with gastrointestinal stromal tumor on regorafenib. Echocardiogram reveals normal systolic function. Regorafenib increases risk of hypertension. Valsartan was prescribed to treat elevated blood pressure.",
         [("Echocardiogram", "EXAM", "normal systolic function", "FINDING", "REVEALS"),
          ("regorafenib", "MEDICATION", "hypertension", "DIAGNOSIS", "INCREASES"),
          ("Valsartan", "MEDICATION", "elevated blood pressure", "DIAGNOSIS", "TREATS")]),

        ("A 57-year-old woman with multiple myeloma treated with bortezomib. Echocardiography reveals diastolic dysfunction. Bortezomib is associated with cardiac failure. Diuretics were prescribed to treat fluid overload.",
         [("Echocardiography", "EXAM", "diastolic dysfunction", "FINDING", "REVEALS"),
          ("bortezomib", "MEDICATION", "cardiac failure", "DIAGNOSIS", "ASSOCIATED_WITH"),
          ("Diuretics", "MEDICATION", "fluid overload", "DIAGNOSIS", "TREATS")]),

        ("Patient with head and neck cancer treated with cetuximab. Skin examination reveals acneiform rash. Cetuximab causes dermatologic toxicity. Doxycycline was used to treat skin reaction.",
         [("Skin examination", "EXAM", "acneiform rash", "FINDING", "REVEALS"),
          ("cetuximab", "MEDICATION", "dermatologic toxicity", "DIAGNOSIS", "CAUSES"),
          ("Doxycycline", "MEDICATION", "skin reaction", "DIAGNOSIS", "TREATS")]),

        ("A 62-year-old patient with kidney cancer on axitinib. Thyroid function test reveals hypothyroidism. Axitinib causes thyroid dysfunction. Levothyroxine was started to treat hypothyroidism.",
         [("Thyroid function test", "EXAM", "hypothyroidism", "FINDING", "REVEALS", 0, 55),
          ("axitinib", "MEDICATION", "thyroid dysfunction", "DIAGNOSIS", "CAUSES"),
          ("Levothyroxine", "MEDICATION", "hypothyroidism", "DIAGNOSIS", "TREATS", 0, 140)]),

        ("Patient with chronic myeloid leukemia treated with ponatinib. Ankle-brachial index reveals peripheral arterial occlusion. Ponatinib increases risk of arterial thrombosis. Clopidogrel was prescribed to reduce thrombotic events.",
         [("Ankle-brachial index", "EXAM", "peripheral arterial occlusion", "FINDING", "REVEALS"),
          ("ponatinib", "MEDICATION", "arterial thrombosis", "DIAGNOSIS", "INCREASES"),
          ("Clopidogrel", "MEDICATION", "thrombotic events", "DIAGNOSIS", "REDUCES")]),

        ("A 53-year-old woman with HER2-positive breast cancer received lapatinib. Echocardiogram reveals mildly reduced ejection fraction. Lapatinib causes cardiac dysfunction. Enalapril treats ventricular dysfunction.",
         [("Echocardiogram", "EXAM", "mildly reduced ejection fraction", "FINDING", "REVEALS"),
          ("lapatinib", "MEDICATION", "cardiac dysfunction", "DIAGNOSIS", "CAUSES"),
          ("Enalapril", "MEDICATION", "ventricular dysfunction", "DIAGNOSIS", "TREATS")]),

        ("Patient with Ewing sarcoma treated with vincristine. Neurological exam reveals sensory neuropathy. Vincristine causes peripheral neurotoxicity. Duloxetine was used to treat neuropathic symptoms.",
         [("Neurological exam", "EXAM", "sensory neuropathy", "FINDING", "REVEALS"),
          ("vincristine", "MEDICATION", "peripheral neurotoxicity", "DIAGNOSIS", "CAUSES"),
          ("Duloxetine", "MEDICATION", "neuropathic symptoms", "DIAGNOSIS", "TREATS")]),

        ("A 68-year-old man with liver cancer on nivolumab. Liver function test reveals elevated transaminases. Nivolumab causes immune-mediated hepatitis. Budesonide was given to treat hepatitis.",
         [("Liver function test", "EXAM", "elevated transaminases", "FINDING", "REVEALS"),
          ("nivolumab", "MEDICATION", "immune-mediated hepatitis", "DIAGNOSIS", "CAUSES"),
          ("Budesonide", "MEDICATION", "hepatitis", "DIAGNOSIS", "TREATS")]),

        ("Patient with small cell lung cancer treated with topotecan. Blood count reveals severe neutropenia. Topotecan causes myelosuppression. Pegfilgrastim was administered to treat neutropenia.",
         [("Blood count", "EXAM", "severe neutropenia", "FINDING", "REVEALS"),
          ("topotecan", "MEDICATION", "myelosuppression", "DIAGNOSIS", "CAUSES"),
          ("Pegfilgrastim", "MEDICATION", "neutropenia", "DIAGNOSIS", "TREATS")]),

        ("A 46-year-old woman with ovarian cancer received olaparib. Blood pressure is normal. Olaparib is associated with anemia. Iron supplementation was started to treat anemia.",
         [("olaparib", "MEDICATION", "anemia", "DIAGNOSIS", "ASSOCIATED_WITH"),
          ("Iron supplementation", "MEDICATION", "anemia", "DIAGNOSIS", "TREATS", 0, 100)]),

        ("Patient with bladder cancer on atezolizumab. Urinalysis reveals proteinuria. Atezolizumab is associated with nephritis. Prednisone was prescribed to treat nephritis.",
         [("Urinalysis", "EXAM", "proteinuria", "FINDING", "REVEALS"),
          ("atezolizumab", "MEDICATION", "nephritis", "DIAGNOSIS", "ASSOCIATED_WITH", 0, 70),
          ("Prednisone", "MEDICATION", "nephritis", "DIAGNOSIS", "TREATS", 0, 110)]),

        ("A 75-year-old patient with colorectal cancer on cetuximab and irinotecan. Stool test reveals diarrhea. Irinotecan causes severe diarrhea. Loperamide was used to treat diarrhea.",
         [("Stool test", "EXAM", "diarrhea", "FINDING", "REVEALS", 0, 65),
          ("irinotecan", "MEDICATION", "severe diarrhea", "DIAGNOSIS", "CAUSES"),
          ("Loperamide", "MEDICATION", "diarrhea", "DIAGNOSIS", "TREATS", 0, 140)]),

        ("Patient with advanced melanoma treated with vemurafenib. Dermatological assessment reveals photosensitivity. Vemurafenib causes cutaneous squamous cell carcinoma. Sunscreen was recommended to reduce skin damage.",
         [("Dermatological assessment", "EXAM", "photosensitivity", "FINDING", "REVEALS"),
          ("vemurafenib", "MEDICATION", "cutaneous squamous cell carcinoma", "DIAGNOSIS", "CAUSES"),
          ("Sunscreen", "MEDICATION", "skin damage", "DIAGNOSIS", "REDUCES")]),

        ("A 64-year-old man with lung cancer received crizotinib. ECG reveals bradycardia. Crizotinib causes QT prolongation. Crizotinib is associated with visual disturbances. Atropine was given to treat bradycardia.",
         [("ECG", "EXAM", "bradycardia", "FINDING", "REVEALS", 0, 50),
          ("crizotinib", "MEDICATION", "QT prolongation", "DIAGNOSIS", "CAUSES"),
          ("crizotinib", "MEDICATION", "visual disturbances", "DIAGNOSIS", "ASSOCIATED_WITH"),
          ("Atropine", "MEDICATION", "bradycardia", "DIAGNOSIS", "TREATS", 0, 160)]),

        ("Patient with medullary thyroid cancer on vandetanib. Blood pressure check reveals severe hypertension. Vandetanib causes QT prolongation. Amlodipine was prescribed to treat hypertension.",
         [("Blood pressure check", "EXAM", "severe hypertension", "FINDING", "REVEALS"),
          ("vandetanib", "MEDICATION", "QT prolongation", "DIAGNOSIS", "CAUSES"),
          ("Amlodipine", "MEDICATION", "hypertension", "DIAGNOSIS", "TREATS")]),

        ("A 55-year-old woman with breast cancer received epirubicin. Echocardiogram reveals decreased contractility. Epirubicin causes myocardial damage. Ramipril was started to treat ventricular impairment. Troponin indicates cardiac injury.",
         [("Echocardiogram", "EXAM", "decreased contractility", "FINDING", "REVEALS"),
          ("epirubicin", "MEDICATION", "myocardial damage", "DIAGNOSIS", "CAUSES"),
          ("Ramipril", "MEDICATION", "ventricular impairment", "DIAGNOSIS", "TREATS"),
          ("Troponin", "EXAM", "cardiac injury", "FINDING", "INDICATES")]),
    ]

    for i, (text, rels) in enumerate(templates_31_50, start=31):
        doc_rels = []
        for rel_tuple in rels:
            h_text, h_type, t_text, t_type, r_type = rel_tuple[:5]
            h_start = rel_tuple[5] if len(rel_tuple) > 5 else 0
            t_start = rel_tuple[6] if len(rel_tuple) > 6 else 0
            doc_rels.append(_make_rel(text, h_text, h_type, t_text, t_type, r_type, h_start, t_start))
        docs.append({"doc_id": f"report_{i:03d}", "text": text, "relations": doc_rels})

    # ──────────────────────────────────────────────────────────────────────
    # DOCUMENTS 51-100: Generated from structured templates
    # ──────────────────────────────────────────────────────────────────────

    agents = [
        ("doxorubicin", "breast cancer"), ("cisplatin", "bladder cancer"),
        ("trastuzumab", "HER2-positive breast cancer"), ("cyclophosphamide", "lymphoma"),
        ("paclitaxel", "ovarian cancer"), ("sunitinib", "renal cell carcinoma"),
        ("bevacizumab", "colorectal cancer"), ("imatinib", "gastrointestinal stromal tumor"),
        ("sorafenib", "hepatocellular carcinoma"), ("rituximab", "non-Hodgkin lymphoma"),
        ("pembrolizumab", "melanoma"), ("nivolumab", "lung cancer"),
        ("carfilzomib", "multiple myeloma"), ("ibrutinib", "chronic lymphocytic leukemia"),
        ("lenalidomide", "multiple myeloma"), ("dasatinib", "chronic myeloid leukemia"),
        ("ponatinib", "chronic myeloid leukemia"), ("vemurafenib", "melanoma"),
        ("osimertinib", "non-small cell lung cancer"), ("palbociclib", "breast cancer"),
        ("cabozantinib", "thyroid cancer"), ("abiraterone", "prostate cancer"),
        ("enzalutamide", "prostate cancer"), ("olaparib", "ovarian cancer"),
        ("rucaparib", "ovarian cancer"),
    ]

    toxicities = [
        ("cardiotoxicity", "CARDIOTOXICITY", "CAUSES"),
        ("heart failure", "DIAGNOSIS", "CAUSES"),
        ("hypertension", "DIAGNOSIS", "CAUSES"),
        ("cardiac arrhythmia", "DIAGNOSIS", "INCREASES"),
        ("ventricular dysfunction", "DIAGNOSIS", "CAUSES"),
        ("myocarditis", "DIAGNOSIS", "CAUSES"),
        ("thromboembolism", "DIAGNOSIS", "INCREASES"),
        ("cardiomyopathy", "DIAGNOSIS", "CAUSES"),
        ("peripheral neuropathy", "DIAGNOSIS", "ASSOCIATED_WITH"),
        ("QT prolongation", "DIAGNOSIS", "CAUSES"),
    ]

    exams_findings = [
        ("Echocardiogram", "reduced ejection fraction"),
        ("ECG", "ST-segment changes"),
        ("Cardiac MRI", "myocardial edema"),
        ("Troponin levels", "elevated troponin"),
        ("Chest X-ray", "cardiomegaly"),
        ("Echocardiography", "wall motion abnormalities"),
        ("BNP measurement", "elevated BNP"),
        ("Holter monitoring", "premature ventricular contractions"),
        ("Doppler ultrasound", "valvular regurgitation"),
        ("CT angiography", "coronary stenosis"),
    ]

    treatments = [
        ("Carvedilol", "heart failure"), ("Metoprolol", "cardiac dysfunction"),
        ("Enalapril", "ventricular dysfunction"), ("Ramipril", "cardiomyopathy"),
        ("Lisinopril", "hypertension"), ("Amlodipine", "hypertension"),
        ("Bisoprolol", "tachycardia"), ("Furosemide", "fluid overload"),
        ("Losartan", "hypertension"), ("Sacubitril", "heart failure"),
    ]

    random.seed(42)
    for i in range(51, 101):
        agent, cancer = random.choice(agents)
        tox_name, tox_type, tox_rel = random.choice(toxicities)
        exam, finding = random.choice(exams_findings)
        treat_drug, treat_cond = random.choice(treatments)

        age = random.randint(40, 80)
        sex = random.choice(["man", "woman"])

        text = (
            f"A {age}-year-old {sex} with {cancer} treated with {agent}. "
            f"{exam} reveals {finding}. "
            f"{agent} {tox_rel.lower().replace('_', ' ').replace('increases', 'increases risk of').replace('associated with', 'is associated with')} {tox_name}. "
            f"{treat_drug} was prescribed to treat {treat_cond}."
        )

        doc_rels = []
        try:
            doc_rels.append(_make_rel(text, exam, "EXAM", finding, "FINDING", "REVEALS"))
        except ValueError:
            pass

        try:
            agent_start_2 = text.index(f"{agent} ", text.index(". ") + 1)
            tox_start = text.index(tox_name, agent_start_2)
            doc_rels.append({
                "head": {"text": agent, "type": "MEDICATION", "start": agent_start_2, "end": agent_start_2 + len(agent)},
                "tail": {"text": tox_name, "type": tox_type, "start": tox_start, "end": tox_start + len(tox_name)},
                "relation": tox_rel,
            })
        except ValueError:
            pass

        try:
            doc_rels.append(_make_rel(text, treat_drug, "MEDICATION", treat_cond, "DIAGNOSIS", "TREATS"))
        except ValueError:
            pass

        if len(doc_rels) >= 2:
            docs.append({"doc_id": f"report_{i:03d}", "text": text, "relations": doc_rels})

    return docs


# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Generate RE gold standard")
    parser.add_argument("--output", default="gold_standard_re.json", help="Output JSON path")
    args = parser.parse_args()

    docs = _build_documents()

    # Validate all offsets
    errors = 0
    total_rels = 0
    for doc in docs:
        for rel in doc["relations"]:
            total_rels += 1
            for endpoint in ["head", "tail"]:
                e = rel[endpoint]
                actual = doc["text"][e["start"]:e["end"]]
                if actual != e["text"]:
                    print(f"ERROR in {doc['doc_id']}: expected '{e['text']}' at [{e['start']}:{e['end']}], got '{actual}'")
                    errors += 1

    if errors:
        print(f"\n{errors} offset errors found! Fix before using.")
    else:
        print(f"All offsets validated: {total_rels} relations in {len(docs)} documents.")

    gold = {
        "metadata": {
            "description": "Gold standard for Relation Extraction evaluation in cardio-oncology",
            "n_documents": len(docs),
            "n_relations": total_rels,
            "relation_types": [
                "CAUSES", "TREATS", "INDICATES", "CONTRAINDICATED",
                "ASSOCIATED_WITH", "REVEALS", "REDUCES", "INCREASES",
            ],
        },
        "documents": docs,
    }

    Path(args.output).write_text(json.dumps(gold, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Written to: {args.output}")

    # Stats
    from collections import Counter
    rel_counts = Counter(r["relation"] for d in docs for r in d["relations"])
    print("\nRelation type distribution:")
    for rel, count in rel_counts.most_common():
        print(f"  {rel:25s} {count}")


if __name__ == "__main__":
    main()