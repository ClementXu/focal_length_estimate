from graphviz import Digraph
import os
import argparse
from PIL import Image

def make_preview(image_path: str, out_dir: str, max_w: int = 320) -> str:
    os.makedirs(out_dir, exist_ok=True)
    preview_path = os.path.join(out_dir, 'input_preview.png')
    img = Image.open(image_path).convert('RGB')
    w, h = img.size
    if w > max_w:
        scale = max_w / w
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    img.save(preview_path)
    return preview_path

def percent_err(pred: float, gt: float) -> float:
    return abs(pred - gt) / max(abs(gt), 1e-12) * 100.0

def build_cmp_table(pred, gt):
    # HTML-like表格：Param | Pred | GT | Δ | Δ%
    rows = []
    def row(name, p, g, fmt="{:.2f}"):
        d = p - g
        de = percent_err(p, g)
        return f"<TR><TD ALIGN='LEFT'>{name}</TD><TD ALIGN='RIGHT'>{fmt.format(p)}</TD><TD ALIGN='RIGHT'>{fmt.format(g)}</TD><TD ALIGN='RIGHT'>{fmt.format(d)}</TD><TD ALIGN='RIGHT'>{fmt.format(de)}%</TD></TR>"
    # Header
    header = "<TR><TD><B>Param</B></TD><TD><B>Pred</B></TD><TD><B>GT</B></TD><TD><B>Δ</B></TD><TD><B>Δ%</B></TD></TR>"
    # Size（一致时Δ为0）
    rows.append(f"<TR><TD ALIGN='LEFT'>Image Size</TD><TD ALIGN='RIGHT'>{pred['W']}x{pred['H']}</TD><TD ALIGN='RIGHT'>{gt['W']}x{gt['H']}</TD><TD ALIGN='RIGHT'>0</TD><TD ALIGN='RIGHT'>0%</TD></TR>")
    # Intrinsics (Original space)
    rows.append(row("fx", pred["fx"], gt["fx"]))
    rows.append(row("fy", pred["fy"], gt["fy"]))
    rows.append(row("cx", pred["cx"], gt["cx"]))
    rows.append(row("cy", pred["cy"], gt["cy"]))
    table = f"""<
    <TABLE BORDER="1" CELLBORDER="1" CELLSPACING="0">
      <TR><TD COLSPAN="5" BGCOLOR="#FFF1CC"><B>Prediction vs Ground Truth (Original Values)</B></TD></TR>
      {header}
      {''.join(rows)}
    </TABLE>
    >"""
    return table

def build_diagram(image_path: str, pred: dict, gt: dict, preprocess_text: str):
    dot = Digraph('FocalPipeline', comment='End-to-End Pipeline')
    dot.attr(rankdir='LR', nodesep='0.6', ranksep='0.8')
    dot.attr('node', shape='box', style='rounded,filled', color='#4F81BD', fillcolor='#EAF2F8', fontname='Helvetica', fontsize='12')
    dot.attr('edge', color='#333333')

    # 输入图片缩略图
    script_dir = os.path.dirname(__file__) if '__file__' in globals() else '.'
    preview_path = make_preview(image_path, os.path.join(script_dir, 'assets'))
    img_src = preview_path.replace('\\', '/')
    inp_label = f'''<
      <TABLE BORDER="0" CELLBORDER="0" CELLSPACING="0">
        <TR><TD><IMG SRC="{img_src}"/></TD></TR>
      </TABLE>
    >'''
    dot.node('inp', label=inp_label, shape='plaintext')

    # 中间网络节点
    dot.node('model', 'FocalEstimator\n(EfficientNet-B2)')

    # 预测 vs 真值对比表
    cmp_label = build_cmp_table(pred, gt)
    dot.node('cmp', label=cmp_label, shape='plaintext')

    # 流程连接：输入 -> 模型 -> 对比表
    dot.edge('inp', 'model')
    dot.edge('model', 'cmp')

    return dot

def default_data():
    # 来自你的示例
    pred = dict(
        W=6205, H=4135,
        fx=3320.17, fy=3318.45, cx=3004.83, cy=1995.21
    )
    gt = dict(
        W=6205, H=4135,
        fx=3409.58, fy=3409.44, cx=3115.16, cy=2064.73
    )
    preprocess_text = (
        "Prediction Result (Preprocess)\n"
        "Original Size: 6205x4135\n"
        "Scale Factor: 0.036100\n"
        "Padding Offset: (left=0, top=37)\n"
        "\n"
        "Scaled Values:\n"
        "  Focal: fx=119.86, fy=119.80\n"
        "  Principal Point: cx=108.47, cy=109.03\n"
    )
    return pred, gt, preprocess_text

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Draw pipeline with input image and Pred vs GT comparison')
    parser.add_argument('--image', type=str, required=True, help='Path to input image (e.g., DSC_0286.JPG)')
    parser.add_argument('--outbase', type=str, default=None, help='Output base path without extension')
    args = parser.parse_args()

    out_dir = os.path.dirname(__file__) if '__file__' in globals() else '.'
    out_base = args.outbase or os.path.join(out_dir, 'focal_pipeline_cmp')

    pred, gt, pre_text = default_data()
    dot = build_diagram(args.image, pred, gt, pre_text)
    dot.render(out_base, format='svg', cleanup=True)
    dot.render(out_base, format='pdf', cleanup=True)
    print(f'Exported: {out_base}.svg and {out_base}.pdf')