"""Generate all figures for the paper."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path

OUT = Path("figures")
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    'font.size': 11,
    'font.family': 'serif',
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'figure.dpi': 300,
})


def fig1_learning_curve():
    """MDL learning curve across wake-sleep iterations."""
    iters = [0, 1, 2, 3, 4, 5, 'Prune']
    mdl =   [3099, 2757, 2567, 2466, 2425, 2408, 2334]
    ops =   [4,    9,    14,   19,   24,   24,   14]
    
    fig, ax1 = plt.subplots(figsize=(6, 3.5))
    
    x = np.arange(len(iters))
    
    color_mdl = '#2563eb'
    color_ops = '#dc2626'
    
    ax1.plot(x, mdl, 'o-', color=color_mdl, linewidth=2, markersize=7, label='Total MDL')
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('Total MDL (bits)', color=color_mdl)
    ax1.tick_params(axis='y', labelcolor=color_mdl)
    ax1.set_xticks(x)
    ax1.set_xticklabels(['Seed'] + [str(i) for i in range(1, 6)] + ['Prune'])
    
    ax2 = ax1.twinx()
    ax2.plot(x, ops, 's--', color=color_ops, linewidth=1.5, markersize=6, label='Library size')
    ax2.set_ylabel('Number of operators', color=color_ops)
    ax2.tick_params(axis='y', labelcolor=color_ops)
    
    # Annotations
    ax1.annotate('+ATRANS\n+PTRANS\n+MTRANS', xy=(1, 2757), fontsize=7,
                xytext=(1.5, 2900), arrowprops=dict(arrowstyle='->', color='gray'),
                color='gray')
    ax1.annotate('Prune\n10 unused ops', xy=(6, 2334), fontsize=7,
                xytext=(5.0, 2200), arrowprops=dict(arrowstyle='->', color='gray'),
                color='gray')
    
    fig.tight_layout()
    fig.savefig(OUT / 'learning_curve.pdf', bbox_inches='tight')
    print("✅ learning_curve.pdf")


def fig2_operator_comparison():
    """Side-by-side operator usage: synthetic vs ATOMIC."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    
    # Synthetic data
    synth_ops = ['MTRANS\n(SET_knows)', 'PTRANS\n(CHANGE_loc)', 'ATRANS\n(MOVE_has)', 
                 'INGEST\n(SET_consumed)', 'Emotion\n(CHANGE_feels)', 'Other']
    synth_pcts = [24, 24, 22, 8, 5, 17]
    synth_colors = ['#3b82f6', '#22c55e', '#f59e0b', '#8b5cf6', '#ec4899', '#94a3b8']
    
    ax1.barh(range(len(synth_ops)), synth_pcts, color=synth_colors, edgecolor='white')
    ax1.set_yticks(range(len(synth_ops)))
    ax1.set_yticklabels(synth_ops, fontsize=9)
    ax1.set_xlabel('Usage (%)')
    ax1.set_title('Synthetic Data (500 events)', fontweight='bold')
    ax1.set_xlim(0, 35)
    ax1.invert_yaxis()
    for i, v in enumerate(synth_pcts):
        ax1.text(v + 0.5, i, f'{v}%', va='center', fontsize=9)
    
    # ATOMIC data
    atomic_ops = ['CHANGE_wants', 'CHANGE_feels', 'CHANGE_is', 'CHANGE_state', 
                  'CHANGE_needs', 'ATRANS\n(SET_has)', 'CHANGE_intends', 'CHANGE_status',
                  'MTRANS\n(SET_knows)', 'PTRANS\n(CHANGE_loc)']
    atomic_pcts = [20, 19, 17, 14, 10, 8, 7, 4, 1, 0.8]
    
    # Color: red for NOT in Schank, blue for in Schank
    atomic_colors = ['#ef4444', '#ef4444', '#ef4444', '#94a3b8', '#ef4444',
                     '#3b82f6', '#ef4444', '#ef4444', '#3b82f6', '#3b82f6']
    
    ax2.barh(range(len(atomic_ops)), atomic_pcts, color=atomic_colors, edgecolor='white')
    ax2.set_yticks(range(len(atomic_ops)))
    ax2.set_yticklabels(atomic_ops, fontsize=9)
    ax2.set_xlabel('Usage (%)')
    ax2.set_title('ATOMIC Data (2,000 events)', fontweight='bold')
    ax2.set_xlim(0, 25)
    ax2.invert_yaxis()
    for i, v in enumerate(atomic_pcts):
        ax2.text(v + 0.3, i, f'{v}%', va='center', fontsize=9)
    
    # Legend
    schank_patch = mpatches.Patch(color='#3b82f6', label='In Schank\'s taxonomy')
    novel_patch = mpatches.Patch(color='#ef4444', label='NOT in Schank')
    ax2.legend(handles=[schank_patch, novel_patch], loc='lower right', fontsize=8)
    
    fig.tight_layout()
    fig.savefig(OUT / 'operator_comparison.pdf', bbox_inches='tight')
    print("✅ operator_comparison.pdf")


def fig3_event_decomposition():
    """Visual example of one event being decomposed into operators."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis('off')
    
    # Title
    ax.text(5, 5.5, '"John mailed Mary the book"', fontsize=14, ha='center', 
            fontweight='bold', style='italic')
    
    # Before state
    before_box = mpatches.FancyBboxPatch((0.3, 3.2), 3.0, 1.8, 
        boxstyle="round,pad=0.15", facecolor='#dbeafe', edgecolor='#2563eb', linewidth=1.5)
    ax.add_patch(before_box)
    ax.text(1.8, 4.7, 'Before', fontsize=10, ha='center', fontweight='bold', color='#2563eb')
    ax.text(1.8, 4.2, '(John, has, book)', fontsize=8, ha='center', family='monospace')
    ax.text(1.8, 3.8, '(John, loc, home)', fontsize=8, ha='center', family='monospace')
    ax.text(1.8, 3.4, '(book, loc, home)', fontsize=8, ha='center', family='monospace')
    
    # After state
    after_box = mpatches.FancyBboxPatch((6.7, 3.2), 3.0, 1.8,
        boxstyle="round,pad=0.15", facecolor='#dcfce7', edgecolor='#16a34a', linewidth=1.5)
    ax.add_patch(after_box)
    ax.text(8.2, 4.7, 'After', fontsize=10, ha='center', fontweight='bold', color='#16a34a')
    ax.text(8.2, 4.2, '(Mary, has, book)', fontsize=8, ha='center', family='monospace', 
            color='#16a34a', fontweight='bold')
    ax.text(8.2, 3.8, '(John, loc, home)', fontsize=8, ha='center', family='monospace', color='gray')
    ax.text(8.2, 3.4, '(book, loc, office)', fontsize=8, ha='center', family='monospace',
            color='#16a34a', fontweight='bold')
    
    # Arrow
    ax.annotate('', xy=(6.5, 4.1), xytext=(3.5, 4.1),
               arrowprops=dict(arrowstyle='->', linewidth=2, color='#6b7280'))
    
    # Operator decomposition
    op_box1 = mpatches.FancyBboxPatch((1.5, 0.5), 2.8, 2.0,
        boxstyle="round,pad=0.15", facecolor='#fef3c7', edgecolor='#d97706', linewidth=1.5)
    ax.add_patch(op_box1)
    ax.text(2.9, 2.2, 'ATRANS', fontsize=11, ha='center', fontweight='bold', color='#d97706')
    ax.text(2.9, 1.7, 'src=John, dst=Mary', fontsize=8, ha='center', family='monospace')
    ax.text(2.9, 1.3, 'prop=has, val=book', fontsize=8, ha='center', family='monospace')
    ax.text(2.9, 0.8, '−(John,has,book)', fontsize=7, ha='center', family='monospace', color='#dc2626')
    ax.text(2.9, 0.6, '+(Mary,has,book)', fontsize=7, ha='center', family='monospace', color='#16a34a')
    
    # Composition symbol
    ax.text(5.0, 1.5, '∘', fontsize=24, ha='center', va='center', color='#6b7280')
    
    op_box2 = mpatches.FancyBboxPatch((5.7, 0.5), 2.8, 2.0,
        boxstyle="round,pad=0.15", facecolor='#fef3c7', edgecolor='#d97706', linewidth=1.5)
    ax.add_patch(op_box2)
    ax.text(7.1, 2.2, 'PTRANS', fontsize=11, ha='center', fontweight='bold', color='#d97706')
    ax.text(7.1, 1.7, 'entity=book', fontsize=8, ha='center', family='monospace')
    ax.text(7.1, 1.3, 'from=home, to=office', fontsize=8, ha='center', family='monospace')
    ax.text(7.1, 0.8, '−(book,loc,home)', fontsize=7, ha='center', family='monospace', color='#dc2626')
    ax.text(7.1, 0.6, '+(book,loc,office)', fontsize=7, ha='center', family='monospace', color='#16a34a')
    
    # Arrow from operators to the transformation
    ax.annotate('', xy=(4.5, 3.2), xytext=(3.5, 2.5),
               arrowprops=dict(arrowstyle='->', linewidth=1.5, color='#d97706', linestyle='dashed'))
    ax.annotate('', xy=(5.5, 3.2), xytext=(6.5, 2.5),
               arrowprops=dict(arrowstyle='->', linewidth=1.5, color='#d97706', linestyle='dashed'))
    
    fig.tight_layout()
    fig.savefig(OUT / 'event_decomposition.pdf', bbox_inches='tight')
    print("✅ event_decomposition.pdf")


def fig4_bpe_analogy():
    """Visual analogy: BPE over characters vs our method over operators."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 4.5), gridspec_kw={'height_ratios': [1, 1]})
    
    for ax in [ax1, ax2]:
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 2.5)
        ax.axis('off')
    
    # BPE row
    ax1.text(0.1, 2.1, 'BPE (text tokenization)', fontsize=11, fontweight='bold', color='#6b7280')
    
    # Step 1
    tokens1 = ['l', 'o', 'w', 'e', 'r', ' ', 'l', 'o', 'w']
    x = 0.2
    for t in tokens1:
        box = mpatches.FancyBboxPatch((x, 1.2), 0.45, 0.6, boxstyle="round,pad=0.05",
            facecolor='#dbeafe', edgecolor='#3b82f6', linewidth=1)
        ax1.add_patch(box)
        ax1.text(x+0.22, 1.5, t, fontsize=9, ha='center', va='center', family='monospace')
        x += 0.5
    
    ax1.annotate('', xy=(5.5, 1.5), xytext=(5.0, 1.5),
                arrowprops=dict(arrowstyle='->', linewidth=1.5, color='gray'))
    
    # Step 2 (merged)
    tokens2 = ['lo', 'w', 'er', ' ', 'lo', 'w']
    x = 5.7
    colors2 = ['#fef3c7', '#dbeafe', '#fef3c7', '#dbeafe', '#fef3c7', '#dbeafe']
    edges2 = ['#d97706', '#3b82f6', '#d97706', '#3b82f6', '#d97706', '#3b82f6']
    for t, c, e in zip(tokens2, colors2, edges2):
        w = 0.45 if len(t) == 1 else 0.7
        box = mpatches.FancyBboxPatch((x, 1.2), w, 0.6, boxstyle="round,pad=0.05",
            facecolor=c, edgecolor=e, linewidth=1)
        ax1.add_patch(box)
        ax1.text(x+w/2, 1.5, t, fontsize=9, ha='center', va='center', family='monospace')
        x += w + 0.05
    
    ax1.text(5.0, 0.6, 'Merge frequent pair\n"l"+"o" → "lo"', fontsize=8, 
            ha='center', color='#d97706', style='italic')
    
    # Our method row
    ax2.text(0.1, 2.1, 'Operator Discovery (event semantics)', fontsize=11, fontweight='bold', color='#6b7280')
    
    # Step 1: generic
    ops1 = ['MOVE_PROP\nhas', 'CHANGE\nloc']
    x = 0.5
    for t in ops1:
        box = mpatches.FancyBboxPatch((x, 1.0), 1.8, 0.8, boxstyle="round,pad=0.05",
            facecolor='#dbeafe', edgecolor='#3b82f6', linewidth=1)
        ax2.add_patch(box)
        ax2.text(x+0.9, 1.4, t, fontsize=8, ha='center', va='center', family='monospace')
        x += 2.0
    
    ax2.annotate('', xy=(5.0, 1.4), xytext=(4.5, 1.4),
                arrowprops=dict(arrowstyle='->', linewidth=1.5, color='gray'))
    
    # Step 2: specialized
    box = mpatches.FancyBboxPatch((5.3, 1.0), 1.5, 0.8, boxstyle="round,pad=0.05",
        facecolor='#fef3c7', edgecolor='#d97706', linewidth=1)
    ax2.add_patch(box)
    ax2.text(6.05, 1.4, 'ATRANS', fontsize=9, ha='center', va='center', 
            family='monospace', fontweight='bold')
    
    ax2.text(7.0, 1.4, '∘', fontsize=18, ha='center', va='center', color='#6b7280')
    
    box2 = mpatches.FancyBboxPatch((7.3, 1.0), 1.5, 0.8, boxstyle="round,pad=0.05",
        facecolor='#fef3c7', edgecolor='#d97706', linewidth=1)
    ax2.add_patch(box2)
    ax2.text(8.05, 1.4, 'PTRANS', fontsize=9, ha='center', va='center', 
            family='monospace', fontweight='bold')
    
    ax2.text(5.0, 0.4, 'Specialize by relation\n+ compose frequent pairs', fontsize=8,
            ha='center', color='#d97706', style='italic')
    
    fig.tight_layout()
    fig.savefig(OUT / 'bpe_analogy.pdf', bbox_inches='tight')
    print("✅ bpe_analogy.pdf")


if __name__ == "__main__":
    fig1_learning_curve()
    fig2_operator_comparison()
    fig3_event_decomposition()
    fig4_bpe_analogy()
    print("\nAll figures generated in figures/")
