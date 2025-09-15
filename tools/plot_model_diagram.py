from graphviz import Digraph
import os

def build_diagram():
    dot = Digraph('FocalEstimator', comment='Focal Estimator Architecture')
    dot.attr(rankdir='LR', nodesep='0.4', ranksep='0.6')
    dot.attr('node', shape='box', style='rounded,filled', color='#4F81BD', fillcolor='#EAF2F8', fontname='Helvetica', fontsize='12')
    dot.attr('edge', color='#333333')

    dot.node('inp', 'Input\n[N x 3 x H x W]')
    dot.node('backbone', 'EfficientNet-B2\n(pretrained, torchvision)\n→ 1000-D')
    dot.node('fc1', 'Linear 1000 → 512')
    dot.node('relu', 'ReLU')
    dot.node('drop', 'Dropout p=0.2')
    dot.node('fc2', 'Linear 512 → 4')
    dot.node('out', 'Output\n[fx, fy, cx, cy]')

    dot.edge('inp', 'backbone')
    dot.edge('backbone', 'fc1', label='1000-D', fontsize='10')
    dot.edge('fc1', 'relu')
    dot.edge('relu', 'drop')
    dot.edge('drop', 'fc2')
    dot.edge('fc2', 'out')

    # 备注：当前代码中 self.pool 未在 forward 使用
    dot.attr('node', shape='note', style='filled', color='#AAAAAA', fillcolor='#F9F9F9')
    dot.node('note', 'Note: AdaptiveAvgPool2d defined\nbut not used in forward().')
    dot.edge('backbone', 'note', style='dashed', arrowhead='none')

    return dot

if __name__ == '__main__':
    out_dir = os.path.dirname(__file__) if '__file__' in globals() else '.'
    out_base = os.path.join(out_dir, 'focal_estimator_arch')
    dot = build_diagram()
    dot.render(out_base, format='svg', cleanup=True)
    dot.render(out_base, format='pdf', cleanup=True)
    print(f'Exported: {out_base}.svg and {out_base}.pdf')