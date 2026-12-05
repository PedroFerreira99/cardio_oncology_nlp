from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def read_if(path):
    return path.read_text(encoding="utf-8").strip() if path.exists() else f"[missing: {path}]"

def main():
    root=PROJECT_ROOT
    parts=[
        ("CHALLENGE — ORACLE",root/"chapter4_results/re_final/challenge/oracle/summary.txt"),
        ("CHALLENGE — PIPELINE",root/"chapter4_results/re_final/challenge/pipeline/summary.txt"),
        ("CARDIO-ONCOLOGY REPORTS — ORACLE",root/"chapter4_results/re_final/reports/oracle/summary.txt"),
        ("CARDIO-ONCOLOGY REPORTS — PIPELINE",root/"chapter4_results/re_final/reports/pipeline/summary.txt"),
    ]
    text=["FINAL RELATION EXTRACTION EVALUATION SUMMARY",""]
    for title,path in parts:
        text += [f"===== {title} =====",read_if(path),""]
    out=root/"chapter4_results/re_final/FINAL_RE_SUMMARY.txt"
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text("\n".join(text),encoding="utf-8")
    print(out.read_text(encoding="utf-8"))

if __name__=="__main__":
    main()
