"""One-time helper: adds the Presentation Maker page to your StudyMate app.py.

Usage (run inside the folder that has app.py and presentation_maker.py):
    python add_presentation.py            # patches app.py (a backup app.py.bak is saved first)
    python add_presentation.py other.py   # patch a differently named file

It only INSERTS three small pieces; none of your existing lines is changed or removed:
  1. an import line before `load_dotenv()`
  2. one extra item at the end of the sidebar page list (after "Quiz")
  3. one extra `elif page == ...:` block just before the FOOTER section
"""
import ast
import re
import shutil
import sys
from pathlib import Path

target = Path(sys.argv[1] if len(sys.argv) > 1 else "app.py")
if not target.exists():
    sys.exit(f"Cannot find {target}. Run this script inside your StudyMate folder.")

src = target.read_text(encoding="utf-8")
if "presentation_maker" in src:
    print("Already added - nothing to do.")
    sys.exit(0)

IMPORT = "from presentation_maker import render_presentation_page, PRESENTATION_PAGE_NAME\n\n"
BRANCH = '''# =========================================================
# PRESENTATION MAKER (new feature)
# =========================================================

elif page == PRESENTATION_PAGE_NAME:
    render_presentation_page(
        select_documents=select_documents,
        retrieve_context=retrieve_context,
        get_db=get_db,
        data_dir=DATA_DIR,
    )


'''

new = src
problems = []

# 1) import (before load_dotenv())
m = re.search(r"^load_dotenv\(\)", new, re.M)
if m:
    new = new[:m.start()] + IMPORT + new[m.start():]
else:
    problems.append("could not find `load_dotenv()` (needed to place the import)")

# 2) sidebar list: add an item after "Quiz"
new2, n = re.subn(r'"Quiz"(,?)(\s*)\]', '"Quiz",\n            PRESENTATION_PAGE_NAME\\2]', new, count=1)
if n:
    new = new2
else:
    problems.append('could not find the sidebar list ending with "Quiz"')

# 3) page branch before the FOOTER section
m = re.search(r"^# =+\n# FOOTER", new, re.M)
if m:
    new = new[:m.start()] + BRANCH + new[m.start():]
else:
    problems.append("could not find the FOOTER section (needed to place the new page)")

if problems:
    print("Could not patch automatically:")
    for p in problems:
        print("  -", p)
    sys.exit("Nothing was changed. Add the 3 pieces by hand (see the instructions you were given).")

try:
    ast.parse(new)
except SyntaxError as e:
    sys.exit(f"Patched file would have a syntax error ({e}). Nothing was changed.")

shutil.copy(target, str(target) + ".bak")
target.write_text(new, encoding="utf-8")
print(f"Done. Presentation Maker added to {target}  (backup: {target}.bak)")
print("Now run:  pip install langgraph python-pptx pillow requests   and   streamlit run", target)
