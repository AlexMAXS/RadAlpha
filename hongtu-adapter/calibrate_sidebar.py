"""侧栏候选坐标，按输入图像实际尺寸输出。"""
import argparse
import json
import sys
from pathlib import Path
from statistics import median

import perception as vision
from verify_actions import CALIBRATION, atomic_write


def peak(scores, expected, radius):
    local = {i: v for i, v in scores.items() if abs(i-expected) <= radius}
    if not local:
        return expected, 0
    best = max(local, key=lambda i: (local[i], -abs(i-expected)))
    # 随机纹理的平均梯度也可能很大，只接受显著高于背景的峰。
    background = median(scores.values())
    excess = local[best]-background
    if excess < max(12, .55*background):
        return expected, 0
    return best, round(min(.99, .5+excess/300), 2)


def analyze(pixels, w, h):
    sx, sy = w/1024, h/768
    def columns(xs, ys):
        return {x: sum(abs(pixels[y][x]-pixels[y][x-1]) for y in ys)/len(ys)
                for x in xs if 0 < x < w and ys}

    scores = columns(range(max(1, int(.75*w)), int(.92*w)+1), range(h))
    left, side = peak(scores, round(868*sx), .1*w)
    xs = range(left, w)
    rows = {y: sum(abs(pixels[y][x]-pixels[y-1][x]) for x in xs)/len(xs)
            for y in range(max(1, round(155*sy)), round(440*sy)) if xs}
    top, horizontal = peak(rows, round(226*sy), 14*sy)
    tab, tab_score = peak(rows, top-round(40*sy), 10*sy)
    tab_y = round((tab+top)/2)
    edge = columns(range(left+1, w), range(top, round(430*sy)))
    centers, confidence = [], []
    for offset in (42, 108):
        center = left + round(offset*sx)
        lo, a = peak(edge, center-round(30*sx), 10*sx)
        hi, b = peak(edge, center+round(30*sx), 10*sx)
        centers.append(round((lo+hi)/2))
        confidence.append(min(a, b, horizontal))
    def candidate(value, score):
        return dict(value=value, method='边缘检测' if score else '几何推算',
                    confidence=score or .25, status='待实测')

    regions = dict(sidebar=candidate([left, 0, w, h], side),
                   minimap=candidate([left+round(12*sx), round(28*sy), w-round(9*sx),
                                      round(165*sy)], 0),
                   cash=candidate([left+round(42*sx), 0, w, round(26*sy)], 0))
    points = {k: candidate([left+round((22+35*i)*sx), tab_y], min(tab_score, horizontal))
              for i, k in enumerate(('build', 'support', 'inf', 'vehicles'))}
    # 阵营、科技和侧栏滚动都会改变图标顺序，仅给出候选。
    for page in ('power refinery barracks factory radar tech', 'defense', 'worker tank aa', 'soldier'):
        for i, key in enumerate(page.split()):
            row, col = divmod(i, 2)
            points[key] = candidate([centers[col], top+round((24+50*row)*sy)], confidence[col])
    return dict(size=[w, h], regions=regions, points=points)


def merge(cal, result, force=False):
    meta = cal.setdefault('points_meta', {})
    for group in ('points', 'regions'):
        for name, entry in result[group].items():
            if not force and meta.get(name, {}).get('status') == '已验证':
                continue
            cal.setdefault(group, {})[name] = entry['value']
            meta[name] = {k: v for k, v in entry.items() if k != 'value'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--image')
    source.add_argument('--live', action='store_true')
    parser.add_argument('--write', action='store_true')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--calibration', type=Path, default=CALIBRATION)
    args = parser.parse_args()
    if args.live:
        image = vision.capture(vision.locate()[1])
    else:
        from PIL import Image
        image = Image.open(args.image)
    with image:
        w, h = image.size
        data = image.convert('L').tobytes()
    if (w, h) != (1024, 768):
        print(f'警告，按实际尺寸 {w}×{h} 输出，不能直接用于 1024×768', file=sys.stderr)
    result = analyze([data[i:i+w] for i in range(0, len(data), w)], w, h)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.write:
        cal = json.loads(args.calibration.read_text('utf8'))
        merge(cal, result, args.force)
        atomic_write(args.calibration, cal)


if __name__ == '__main__':
    main()
