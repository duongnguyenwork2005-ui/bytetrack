"""Sinh riêng hai bảng TN23 từ số tổng hợp đã kiểm trên Nano."""
from pathlib import Path
import json

BASE = Path(__file__).resolve().parents[1]
MODES = [('goc', 'Gốc'), ('doi_chung7', 'Đối chứng 7 epoch'), ('cat50', 'Cắt kênh 7 epoch'),
         ('dau_vao352', r'$352\times608$'), ('dau_vao320', r'$320\times576$')]

def fmt(x, digits=2):
    if digits == 0:
        return format(round(x), ',').replace(',', r'\,')
    return f'{x:.{digits}f}'.replace('.', ',')

def table(name, caption, label, header, rows, note):
    text = r'\par\smallskip\noindent\begin{minipage}{\textwidth}' + '\n'
    text += r'\centering\small\setlength{\tabcolsep}{4pt}' + '\n'
    text += '\\captionof{table}{' + caption + '}\n\\label{' + label + '}\n'
    text += r'\begin{tabular}{@{}l' + 'r' * (len(header)-1) + r'@{}}' + '\n\\toprule\n'
    text += ' & '.join(header) + r'\\\midrule' + '\n'
    text += '\n'.join(' & '.join(row) + r'\\' for row in rows)
    text += '\n\\bottomrule\\end{tabular}\n'
    text += r'\par\smallskip\begin{minipage}{.97\textwidth}\footnotesize ' + note
    text += '\\end{minipage}\n\\end{minipage}\\par\\smallskip\n'
    with (BASE/'bang'/(name+'.tex')).open('w', encoding='utf8', newline='') as f:
        f.write(text)

def render_tables():
    d = json.loads((BASE/'tai-lieu/nano-v8n-giam-mo-hinh.json').read_bytes())['modes']
    rows = [[name, fmt(d[key]['speed']['mean_FPS']), fmt(100*d[key]['ap']['mAP50']),
             fmt(100*d[key]['ap']['mAP50_95'])] for key, name in MODES]
    table('05-nano-prune', 'Tốc độ và chất lượng phát hiện khi giảm mô hình YOLOv8n mixed5.',
          'tab:nano-prune', ['Cấu hình', 'FPS', r'mAP50 (\%)', r'mAP50--95 (\%)'], rows,
          r'FPS trung bình trên 80 đoạn; AP trên 7\,190 ảnh val nội bộ. Cùng TensorRT FP16 và gói xử lý trước hợp nhất SiLU. Nguồn: \hyperref[exp:tn23]{TN2}.')
    rows = []
    for key, name in MODES:
        t = d[key]['tracking']
        rows.append([name, fmt(100*t['bdd']['hota']), fmt(100*t['ua']['hota']),
                     fmt(t['bdd']['idsw'], 0), fmt(t['ua']['idsw'], 0),
                     fmt(t['bdd']['fn'], 0), fmt(t['ua']['fn'], 0)])
    table('05-nano-prune-tracking', 'Chất lượng theo dõi sau khi giảm mô hình YOLOv8n mixed5.',
          'tab:nano-prune-tracking', ['Cấu hình', r'\shortstack{HOTA BDD\\(\%)}',
          r'\shortstack{HOTA UA\\(\%)}', 'IDSW BDD', 'IDSW UA', 'FN BDD', 'FN UA'], rows,
          r'KF trên 40 đoạn BDD100K và 40 đoạn UA-DETRAC, mỗi đoạn 150 ảnh. Nguồn: \hyperref[exp:tn23]{TN2}.')

if __name__ == '__main__':
    render_tables()
