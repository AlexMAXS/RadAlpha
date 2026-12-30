import json
import time
from datetime import datetime


class Archive:
    def __init__(self, directory):
        self.directory = directory
        self.active = None
        self.paths = []

    def start(self):
        if self.active:
            return
        self.directory.mkdir(exist_ok=True, parents=True)
        day = time.strftime('%Y%m%d')
        number = 1
        while True:
            path = self.directory / f'bo5-{day}-game{number}.jsonl'
            try:
                path.touch(exist_ok=False)
                break
            except FileExistsError:
                number += 1
        self.active = path
        self.paths.append(str(path))
        self.started = time.monotonic()

    def write(self, event, **fields):
        record = dict(time=datetime.now().astimezone().isoformat(timespec='milliseconds'),
                      event=event, **fields)
        with self.active.open('a', encoding='utf8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')

    def finish(self, result, timeout, score):
        self.start()
        self.write('game_end', result=result, timeout=timeout, score=score,
                   duration_s=round(time.monotonic()-self.started, 3))
        self.active = None
