"""Render measured detector training history without treating 1-mAP as loss."""
import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def plot(history, output, validation_images=800):
    history, output = Path(history), Path(output)
    rows = json.loads(history.read_text(encoding='utf-8'))
    if not rows:
        raise ValueError('Training history is empty')
    rows = sorted(rows, key=lambda r: r['epoch'])
    if len({r['epoch'] for r in rows}) != len(rows):
        raise ValueError('Duplicate epoch entries')
    for row in rows:
        if not all(math.isfinite(row[k]) for k in ['train_loss', 'validation_map']):
            raise ValueError('History contains nonfinite measurements')
    epochs = [r['epoch']+1 for r in rows]
    losses = [r['train_loss'] for r in rows]
    maps = [100*r['validation_map'] for r in rows]
    best = max(range(len(rows)), key=lambda i: maps[i])
    measured_at = datetime.fromtimestamp(history.stat().st_mtime, ZoneInfo('Europe/Berlin'))
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.3))
    fig.set_facecolor('#f6f8fc')
    for ax in axes:
        ax.set_facecolor('white')
        ax.grid(axis='y', color='#dce2eb', linewidth=.7)
        ax.set_axisbelow(True)
        ax.set_xlabel('Abgeschlossene Epoche')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlim(max(0, epochs[0]-.6), epochs[-1]+.8)
    axes[0].plot(epochs, losses, '-o', color='#d26a22', linewidth=2, markersize=4)
    axes[0].set_title('Trainingsverlust', loc='left', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Gesamter Detektions-Loss (kleiner ist besser)')
    axes[0].set_ylim(bottom=0)
    axes[0].annotate(f'{losses[-1]:.3f}', (epochs[-1], losses[-1]), xytext=(-4, 12),
                     textcoords='offset points', ha='right', color='#a14c13', fontweight='bold')
    axes[1].plot(epochs, maps, '-o', color='#2468b4', linewidth=2, markersize=4)
    axes[1].scatter([epochs[best]], [maps[best]], marker='*', s=170, color='#13836b', zorder=4)
    axes[1].set_title('Validierungsqualität', loc='left', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Box-mAP @ IoU 0,50–0,95 (%) · größer ist besser')
    axes[1].set_ylim(0, max(maps)*1.28)
    axes[1].annotate(f'Bester Stand: {maps[best]:.1f} %\nEpoche {epochs[best]}',
                     (epochs[best], maps[best]), xytext=(0, 20), textcoords='offset points',
                     ha='center', fontsize=10, color='#106e59',
                     arrowprops=dict(arrowstyle='-', color='#13836b'))
    axes[1].annotate(f'Zuletzt: {maps[-1]:.1f} %', (epochs[-1], maps[-1]), xytext=(-3, -25),
                     textcoords='offset points', ha='right', color='#18558c', fontweight='bold')
    fig.suptitle('WeedAnalyzer · Lernen des Beikrautdetektors', x=.07, y=.98, ha='left',
                 fontsize=18, fontweight='bold', color='#15253d')
    fig.text(.07, .905, f'Faster R-CNN / ResNet50-FPN · {len(rows)} abgeschlossene Epochen · '
             f'{validation_images} Validierungsbilder', color='#526079')
    fig.text(.07, .025, f'Stand: {measured_at:%d.%m.%Y %H:%M} MEZ · Rohmesswerte ohne Glättung · '
             'Validierung, noch kein finaler Test', fontsize=9, color='#526079')
    fig.tight_layout(rect=(.025, .06, .995, .88), w_pad=3)
    output.parent.mkdir(parents=True, exist_ok=True)
    for extension in ['.png', '.pdf']:
        fig.savefig(output.with_suffix(extension), dpi=170, facecolor=fig.get_facecolor())
    plt.close(fig)
    with output.with_suffix('.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['epoch', 'train_loss', 'validation_map', 'lr'])
        writer.writeheader()
        writer.writerows({key: (r[key]+1 if key == 'epoch' else r[key]) for key in writer.fieldnames} for r in rows)
    print(json.dumps({'epochs': len(rows), 'best_epoch': epochs[best], 'best_map_percent': maps[best],
                      'last_map_percent': maps[-1], 'train_loss_first': losses[0], 'train_loss_last': losses[-1]}))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--history', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--validation-images', type=int, default=800)
    a = p.parse_args()
    plot(a.history, a.output, a.validation_images)
