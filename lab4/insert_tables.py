"""Обновляет блок таблиц в README: заменяет между заголовком '### 5.1.'
и '### 5.2.' актуальным содержимым report/tables.md."""
from pathlib import Path

LAB = Path(__file__).resolve().parent
readme = LAB.parent / "README.md"
text = readme.read_text(encoding="utf-8")

tables = (LAB / "report" / "tables.md").read_text(encoding="utf-8")
# убираем H1 и пустые строки в начале
lines = tables.splitlines()
while lines and (lines[0].startswith("# ") or not lines[0].strip()):
    lines.pop(0)
block = "\n".join(lines).strip()

start_marker = "### 5.1. Сильная масштабируемость\n"
end_marker = "\n### 5.2. Влияние параметров задачи (Часть 2)"

s = text.index(start_marker) + len(start_marker)
e = text.index(end_marker)
head_after = text[s:e]
# сохраняем вводную фразу из начала текущего блока до первого '### Набор'
first_tbl = head_after.find("### Набор A")
if first_tbl >= 0:
    intro = head_after[:first_tbl]
else:
    intro = "\n\nПолные таблицы — в `report/tables.md`, графики — в `report/plots/strong_time.png`, `strong_speedup.png`, `strong_efficiency.png`, `cg_comparison.png`, `amdahl.png`.\n\n"

new_text = text[:s] + intro + block + "\n" + text[e:]
readme.write_text(new_text, encoding="utf-8")
print("README: блок таблиц обновлён")
