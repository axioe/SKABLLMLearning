"""CI 스모크 테스트: 깨끗한 환경에서 서비스가 처음부터 끝까지 동작하는지 확인한다.

외부 API(Gemini)·Ollama 없이 돈다. LLM은 가짜 클라이언트로 바꿔 프롬프트 조립까지만 확인한다.
    python tests/smoke_test.py          # 전체
    python tests/smoke_test.py --live   # GEMINI_API_KEY가 있으면 실제 LLM 호출까지 (로컬 리허설용)

종료 코드 0 = 통과, 1 = 실패. GitHub Actions와 복원 리허설이 같은 스크립트를 쓴다.
"""
import os
import sys
import time
import traceback
import warnings
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

LIVE = '--live' in sys.argv
if not LIVE:
    # 실제 키가 .env에 있어도 CI와 같은 조건(키 없음, BM25만)으로 확인한다
    os.environ['GEMINI_API_KEY'] = ''
    os.environ['EMBEDDING_BACKEND'] = 'none'
    os.environ['LLM_BACKEND'] = 'gemini'

# 회귀 기준: 저장된 모델의 시연 실험별 LSTM AE F1 (평가 구간, 결정적 추론이라 값이 바뀌면 모델·전처리가 바뀐 것)
F1_EXPECTED = {'valve1/0': 0.7716, 'other/7': 0.9830, 'other/12': 0.6952, 'other/14': 0.9278}
F1_TOL = 0.01
EXPECTED_CHUNKS = 23

results = []


def check(name):
    def deco(fn):
        t0 = time.perf_counter()
        try:
            detail = fn() or ''
            results.append((True, name, time.perf_counter() - t0, detail))
        except Exception as e:
            results.append((False, name, time.perf_counter() - t0, f'{type(e).__name__}: {e}'))
            traceback.print_exc()
        return fn
    return deco


@check('1. 설정·필수 파일')
def _():
    import config
    import train_models as tm
    missing = [p for p in [tm.DEMO_DATA, config.KNOWLEDGE_DIR, config.DATA_DIR] if not Path(p).exists()]
    for name in tm.DEMO:
        stem = name.replace('/', '_')
        missing += [p for p in [config.MODEL_DIR / f'{stem}.keras', config.MODEL_DIR / f'{stem}.pkl'] if not p.exists()]
    assert not missing, f'없는 파일: {missing}'
    return f'시연 실험 {len(tm.DEMO)}개, 인덱스 폴더 {config.INDEX_DIR}'


detector = None


@check('2. 딥러닝 모델 로드·판정')
def _():
    global detector
    from anomaly_detector import PumpAnomalyDetector
    from ui_common import representative_row
    detector = PumpAnomalyDetector()
    out = []
    for name in detector.experiments:
        fault = detector.detect_at(name, representative_row(detector, name, 'fault'))
        normal = detector.detect_at(name, representative_row(detector, name, 'normal'))
        assert fault.window.shape == (10, 8) and fault.recon.shape == (10, 8)
        assert abs(sum(c.share for c in fault.contributions) - 100) < 1e-6
        assert len(fault.model_votes) == 6, fault.model_votes.keys()   # LSTM·Conv1D·Conv2D·Dense AE, IF, 평균 이탈
        assert fault.score > normal.score, f'{name}: 고장 점수({fault.score:.3f}) <= 정상 점수({normal.score:.3f})'
        out.append(f'{name} 고장 {fault.ratio:.1f}배/정상 {normal.ratio:.2f}배')
    return ', '.join(out)


@check('3. 모델 성능 회귀 (F1)')
def _():
    import numpy as np
    import train_models as tm
    got = {}
    for name in detector.experiments:
        tl = detector.score_timeline(name)
        ev = tl[(tl['row'] >= tm.TRAIN_SIZE) & tl['score'].notna()]
        pred = (ev['score'] > detector.thresholds(name)[tm.REPRESENTATIVE]).astype(int).values
        y = ev['anomaly'].values
        tp, fp, fn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum())
        got[name] = 2 * tp / max(2 * tp + fp + fn, 1)
    if os.getenv('PRINT_F1'):
        print({k: round(v, 4) for k, v in got.items()})
    bad = {k: (round(v, 4), F1_EXPECTED[k]) for k, v in got.items() if abs(v - F1_EXPECTED[k]) > F1_TOL}
    assert not bad, f'F1 변화 (실측, 기준): {bad}'
    return ', '.join(f'{k} {v:.3f}' for k, v in got.items()) + f' (평균 {np.mean(list(got.values())):.3f})'


kb = None


@check('4. RAG 지식베이스')
def _():
    global kb
    from knowledge_base import MaintenanceKnowledgeBase
    kb = MaintenanceKnowledgeBase()
    kb.warm_up()
    assert len(kb.chunks) == EXPECTED_CHUNKS, f'청크 {len(kb.chunks)}개 (기준 {EXPECTED_CHUNKS})'
    hits = kb.search('진동 높음 원인 점검', mode='bm25')
    assert len(hits) == 4 and hits[0].score == 1.0
    assert kb.section('긴급도별 대응'), '긴급도별 대응 섹션 없음'
    mode = 'hybrid' if kb.vector_ok else 'BM25만'
    return f'청크 {len(kb.chunks)}개, 검색 {mode}, 1위: {hits[0].cite()}'


class FakeLLM:
    name = 'fake'

    def __init__(self):
        self.calls = []

    def chat(self, system, user):
        self.calls.append((system, user))
        return '## 점검 항목\n1. 테스트 응답 [1]'

    def status(self):
        return True, 'fake'


@check('5. LLM 어시스턴트')
def _():
    from llm_advisor import LLMClient, MaintenanceAdvisor
    from ui_common import representative_row
    name = 'valve1/0'
    result = detector.detect_at(name, representative_row(detector, name, 'fault'))
    llm = LLMClient() if LIVE else FakeLLM()
    advice = MaintenanceAdvisor(kb, llm).advise(result)
    assert advice.text.strip() and advice.sources, '답변 또는 근거 문서 없음'
    if not LIVE:
        prompt = llm.calls[0][1]
        assert '[1]' in prompt and name not in prompt, '근거 번호가 없거나 정답(실험 이름)이 프롬프트에 노출됨'
    return f'모델 {advice.model}, 근거 {len(advice.sources)}개, 질의 "{advice.query}", {advice.seconds:.1f}s'


@check('6. 정비 리포트 생성')
def _():
    from llm_advisor import Advice
    from report_builder import ReportBuilder
    result = detector.detect_at('valve1/0', 500)
    md, pdf = ReportBuilder().build(result, Advice(text='테스트', sources=[], query='q', model='fake', seconds=0.0))
    assert '테스트' in md
    return f'Markdown {len(md)}자, PDF {"생성" if pdf else "생략 (한글 글꼴 없음)"}'


@check('7. Streamlit 앱 기동 (AppTest)')
def _():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / 'streamlit_app.py'), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    return f'예외 없음, 제목 {len(at.title)}개, 버튼 {len(at.button)}개'


if __name__ == '__main__':
    width = max(len(n) for _, n, _, _ in results)
    print('\n' + '=' * 70)
    for ok, name, sec, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name:<{width}}  {sec:6.1f}s  {detail}")
    failed = sum(not ok for ok, *_ in results)
    print('=' * 70 + f'\n{len(results) - failed}/{len(results)} 통과')
    sys.exit(1 if failed else 0)
