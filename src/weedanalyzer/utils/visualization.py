from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

COLORS = np.array([[125, 85, 45], [40, 200, 50], [240, 210, 30], [160, 100, 80], [50, 100, 240]], np.uint8)


def colorize(mask):
    out = np.zeros((*mask.shape, 3), np.uint8)
    valid = mask < len(COLORS)
    out[valid] = COLORS[mask[valid]]
    out[~valid] = [160, 160, 160]
    return out


def panel(rgb, truth, pred, objects, path):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax in axes: ax.axis('off')
    axes[0].imshow(rgb); axes[0].set_title('RGB')
    axes[1].imshow(colorize(truth) if truth is not None else np.zeros_like(rgb)); axes[1].set_title('Ground truth' if truth is not None else 'No ground truth')
    axes[2].imshow(colorize(pred)); axes[2].set_title('Prediction')
    axes[3].imshow((.65*rgb+.35*colorize(pred)).astype(np.uint8)); axes[3].set_title('Overlay / detections')
    for obj in objects:
        x1, y1, x2, y2 = obj['bbox']
        axes[3].add_patch(plt.Rectangle((x1, y1), x2-x1, y2-y1, fill=False, color='yellow'))
        axes[3].plot(*obj['center'], 'r+')
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_history(history, path):
    fig, ax = plt.subplots()
    for key in ['train_loss', 'validation_loss']:
        ax.plot([r['epoch'] for r in history], [r[key] for r in history], label=key)
    ax.set_xlabel('Epoch'); ax.legend(); fig.tight_layout(); fig.savefig(path); plt.close(fig)


def error_plots(truth, pred, directory):
    path = Path(directory)
    a, b = np.asarray(truth), np.asarray(pred)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].scatter(a, b); axes[0].plot([0, 100], [0, 100], 'k--')
    axes[0].set(xlabel='Reference coverage (%)', ylabel='Predicted coverage (%)')
    axes[1].hist(b-a, bins=min(20, max(1, len(a)))); axes[1].set(xlabel='Error (percentage points)', ylabel='Images')
    fig.tight_layout(); fig.savefig(path/'coverage_errors.png'); plt.close(fig)


def detection_panel(rgb, prediction, target, path, names=None, threshold=.5):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax in axes: ax.axis('off'); ax.imshow(rgb)
    axes[0].set_title('RGB'); axes[1].set_title('Annotated objects'); axes[2].set_title('Predicted objects')
    for ax, data in [(axes[1], target), (axes[2], prediction)]:
        for index, box in enumerate(data['boxes'].cpu().numpy()):
            if 'scores' in data and data['scores'][index] < threshold: continue
            x1, y1, x2, y2 = box
            ax.add_patch(plt.Rectangle((x1, y1), x2-x1, y2-y1, fill=False, color='yellow'))
            ax.plot((x1+x2)/2, (y1+y2)/2, 'r+')
            if names:
                text = names.get(str(int(data['labels'][index])),str(int(data['labels'][index])))
                if 'scores' in data: text += f" {float(data['scores'][index]):.2f}"
                ax.text(x1,y1,text,fontsize=5,color='white',bbox=dict(facecolor='black',alpha=.6,pad=1))
            if 'masks' in data:
                m = data['masks'][index].cpu().numpy().squeeze() >= .5
                overlay = np.zeros((*m.shape, 4)); overlay[m] = [0, 1, 0, .3]
                ax.imshow(overlay)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def reliability_plot(confidences, correct, path):
    confidences, correct = np.asarray(confidences), np.asarray(correct)
    xs, ys = [], []
    for lo in np.arange(0, 1, .1):
        chosen = (confidences >= lo) & (confidences <= lo+.1 if lo > .89 else confidences < lo+.1)
        if chosen.any(): xs.append(confidences[chosen].mean()); ys.append(correct[chosen].mean())
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], 'k--'); ax.plot(xs, ys, 'o-')
    ax.set(xlabel='Mean confidence', ylabel='Observed accuracy', xlim=(0, 1), ylim=(0, 1))
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
