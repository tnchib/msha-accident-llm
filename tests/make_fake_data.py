"""Create a small fake Accidents.zip in the MSHA schema, for smoke-testing the pipeline only.
Never use for results."""
import random
import sys
import zipfile
from pathlib import Path

random.seed(0)
CLASSES = {
    "HANDLING OF MATERIALS": ["lifting a {o} and felt pain in lower back", "was carrying a {o} when it slipped and pinched finger"],
    "SLIP OR FALL OF PERSON": ["slipped on wet {s} and fell injuring knee", "stepped off {o} lost footing and fell"],
    "POWERED HAULAGE": ["haul truck struck {o} jarring operator", "shuttle car ran over {o} while backing"],
    "MACHINERY": ["hand caught in {o} conveyor tail pulley", "was greasing {o} when the crusher started"],
    "HAND TOOLS": ["hammer glanced off {o} striking hand", "wrench slipped off {o} bolt cutting finger"],
    "FALL OF ROOF OR BACK": ["rock fell from roof striking {o} shoulder", "draw rock fell from back onto {o}"],
    "ELECTRICAL": ["received shock while working on {o} cable", "arc flash occurred at {o} panel"],
    "STEPPING OR KNEELING ON OBJECT": ["stepped on a {o} and rolled ankle", "was kneeling on {o} and injured knee"],
    "OTHER": ["employee reported {o} irritation after shift", "got dust in {o} eye while walking"],
    "EXPLODING VESSELS UNDER PRESSURE": ["hydraulic hose on {o} burst under pressure"],
}
OBJ = ["roof bolter", "belt", "loader", "steel plate", "ladder", "walkway", "rib", "cable", "pump", "rock"]
SURF = ["walkway", "stairs", "ramp", "floor"]
weights = [30, 25, 15, 12, 6, 5, 3, 2, 1.5, 0.5]

out = Path(sys.argv[1] if len(sys.argv) > 1 else "tests/fake/Accidents.zip")
out.parent.mkdir(parents=True, exist_ok=True)
hdr = ["MINE_ID", "DOCUMENT_NO", "SUBUNIT", "ACCIDENT_DT", "CAL_YR", "DEGREE_INJURY", "MINING_EQUIP",
       "CLASSIFICATION", "ACCIDENT_TYPE", "NARRATIVE", "COAL_METAL_IND"]
rows = ["|".join(hdr)]
for i in range(12000):
    yr = random.randint(2008, 2025)
    cls = random.choices(list(CLASSES), weights)[0]
    txt = random.choice(CLASSES[cls]).format(o=random.choice(OBJ), s=random.choice(SURF))
    txt = f'EE {txt}. "{random.choice(["Was", "Employee was"])}" sent to clinic {random.randint(1, 999)}.'
    if random.random() < 0.15: cls = random.choices(list(CLASSES), weights)[0]   # label noise
    if random.random() < 0.02: cls = random.choice(["?", "NO VALUE FOUND"])
    if random.random() < 0.01: txt = "N/A"
    rows.append("|".join([str(random.randint(1, 9999)), f"2{i:011d}", "UNDERGROUND", f"{yr}-01-01", str(yr),
                          "DAYS AWAY FROM WORK ONLY", "?", cls, "?", txt, random.choice("CM")]))
rows += rows[1:200]  # duplicates
with zipfile.ZipFile(out, "w") as z:
    z.writestr("Accidents.txt", "\n".join(rows).encode("latin-1"))
print("wrote", out)
