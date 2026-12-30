"""Display/execution only. Never passed to aggregation or inference."""
import time

SOURCE = '内存只读·非模型输入'


def visible(row):
    return row.get('own') is True or (row.get('own') is False and row.get('visible') is True)


class Notebook:
    def __init__(self):
        self.seen = {}
        self.current = []
        self.session = None

    def update(self, state, window, now=None):
        now = time.time() if now is None else now
        if window != self.session or state.get('frame', 0) < getattr(self, 'frame', 0):
            self.seen.clear()
        self.session, self.frame = window, state.get('frame', 0)
        self.current = []
        active = set()
        for group in ('units', 'buildings'):
            for row in state.get(group, ()):
                if not visible(row):
                    continue
                item = {k: row[k] for k in ('kind', 'own', 'x', 'y') if k in row}
                self.current.append(item)
                if 'id' in row:
                    key = (group, row['id'])
                    active.add(key)
                    if row['own']:
                        self.seen.pop(key, None)
                    else:
                        self.seen[key] = dict(item, last_seen=now)
        self.active = active
        self.seen = {k:r for k,r in self.seen.items() if now-r['last_seen'] < 60}

    def snapshot(self, now=None):
        now = time.time() if now is None else now
        lost = [dict(r, confidence=round(1-max(0, now-r['last_seen'])/60, 5))
                for k,r in self.seen.items() if k not in self.active and now-r['last_seen'] < 60]
        return dict(source=SOURCE, current=self.current, lost=lost)
