"""Check that every notebook Python cell is syntactically valid."""
from pathlib import Path
import ast
import json

root = Path(__file__).resolve().parents[1]
notebook = json.loads((root / 'notebooks/Chay_thu_ByteTrack.ipynb').read_text(encoding='utf-8'))
for index, cell in enumerate(notebook['cells']):
    if cell['cell_type'] == 'code':
        ast.parse(''.join(cell['source']), filename='cell_' + str(index))
print('Notebook Python cells: PASS')
