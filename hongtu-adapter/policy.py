from perception import ROOT
from schema import HISTORY, FRAME_FEATURES, N_ACTIONS

MODELS = ROOT / 'models'


def models():
    return sorted(p.name for p in MODELS.glob('*') if p.is_file()
                  and not p.is_symlink() and p.suffix.lower() == '.onnx')


class Policy:
    def __init__(self, name=''):
        self.session = None
        self.label = '规则占位（等待）'
        self.reset()
        if name:
            if name not in models():
                raise ValueError('模型不存在')
            try:
                import onnxruntime as ort
            except ImportError:
                self.label += '，缺少 ONNX Runtime'
                return
            self.session = ort.InferenceSession(str(MODELS/name), providers=['CPUExecutionProvider'])
            self.label = name

    def reset(self):
        self.state = {'history': [], 'lstm': {}}

    def step(self, frame, mask, state=None):
        state = self.state if state is None else state
        if (len(frame) != FRAME_FEATURES or len(mask) != N_ACTIONS or not mask[0]
                or any(type(x) not in (int, float) for x in frame)
                or any(type(x) is not bool for x in mask)):
            raise ValueError('输入协议错误')
        frame = list(frame)
        frames = state['history'] or [frame] * HISTORY
        if len(frames) != HISTORY or any(len(f) != FRAME_FEATURES for f in frames):
            raise ValueError('历史帧协议错误')
        state['history'] = frames[1:] + [frame]
        if self.session is None:
            return 0
        import numpy as np
        feeds = {'observation': np.asarray(state['history'], dtype=np.float32).reshape(1, HISTORY * FRAME_FEATURES),
                 'action_mask': np.asarray([mask], dtype=np.bool_)}
        action = int(self.session.run(['action'], feeds)[0].item())
        if not 0 <= action < N_ACTIONS or not mask[action]:
            raise ValueError('非法动作')
        return action
