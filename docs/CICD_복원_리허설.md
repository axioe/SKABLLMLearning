# CI/CD 구성과 복원 리허설

저장소만 남아 있어도 서비스를 다시 세울 수 있는지, 잘못된 변경을 배포 전에 잡고 되돌릴 수 있는지 실제로 확인한 기록입니다.

- 리허설 일자: 2026-12-01
- 기준 커밋: `1786590` (Store FAISS index in temp folder when project path is non-ASCII)
- 환경: Windows 10, Python 3.12.6, GitHub `axioe/SKABLLMLearning`에서 새로 clone

## 1. 파이프라인 구조

```
개발 PC ──push──▶ GitHub main ──▶ [CI] GitHub Actions (.github/workflows/ci.yml)
                                  │   Ubuntu · Python 3.12 · requirements.txt · packages.txt
                                  │   ① 비밀 정보 검사  ② tests/smoke_test.py (7개 검사)
                                  │
                                  └─▶ [CD] Streamlit Community Cloud 자동 재배포
                                         https://skabllmlearning.streamlit.app/
```

- **CI**는 Streamlit Cloud와 같은 조건(Linux, Python 3.12, 같은 설치 목록)에서 돌아서, 배포 서버에서 깨질 변경을 먼저 잡습니다.
- **CD**는 Streamlit Cloud가 `main` 푸시를 받아 자동으로 다시 설치·실행합니다. 따로 배포 스크립트가 없으므로 **CI가 실패한 커밋은 main에 두지 않는 것**이 배포 게이트입니다.
- CI는 외부 API를 부르지 않습니다. Gemini 키 없이 BM25 검색과 가짜 LLM으로 프롬프트 조립까지만 확인하므로, 비용이 들지 않고 GitHub에 키를 둘 필요가 없습니다.

## 2. 스모크 테스트 (`tests/smoke_test.py`)

| # | 검사 | 실패하면 의심할 것 |
|---|---|---|
| 1 | 설정·필수 파일 (모델 `.keras`/`.pkl`, `demo_data.pkl`, 지식 문서, 데이터) | 커밋에서 빠진 파일, `.gitignore` 실수 |
| 2 | 딥러닝 모델 로드·판정 (실험 4개, 고장 점수 > 정상 점수, 기여도 합 100%, 비교 모델 6종) | keras/TensorFlow 버전, 모델 파일 손상 |
| 3 | **모델 성능 회귀**: 실험별 LSTM AE F1이 기준값 ±0.01 | 전처리·임계값·모델 교체 |
| 4 | RAG 지식베이스: 청크 23개, 검색 결과 4개, '긴급도별 대응' 섹션 | 문서 수정, `CHUNK_SIZE` 변경 |
| 5 | LLM 어시스턴트: 근거 번호가 프롬프트에 있고, **정답(실험 이름)이 프롬프트에 없음** | 프롬프트 템플릿 변경 |
| 6 | 정비 리포트 생성 (Markdown, 한글 글꼴이 있으면 PDF) | fpdf2, fonts-nanum |
| 7 | Streamlit 앱 기동 (`AppTest`로 화면 스크립트 실행, 예외 없음) | 화면 코드 오류, 패키지 누락 |

F1 기준값 (평가 구간, 결정적 추론이라 값이 바뀌면 모델이나 전처리가 바뀐 것):

| 실험 | valve1/0 | other/7 | other/12 | other/14 |
|---|---|---|---|---|
| F1 | 0.7716 | 0.9830 | 0.6952 | 0.9278 |

모델을 다시 학습해 기준이 바뀌는 것이 의도된 변경이라면, `PRINT_F1=1`로 실행해 나온 값으로 `F1_EXPECTED`를 고쳐 같은 커밋에 넣습니다.

```powershell
.venv\Scripts\python.exe tests\smoke_test.py          # CI와 같은 조건 (키 없음, BM25만)
.venv\Scripts\python.exe tests\smoke_test.py --live   # .env의 키·Ollama로 실제 LLM 호출까지
```

## 3. 복원 리허설: 저장소에서 서비스 다시 세우기

### 절차

```powershell
git clone https://github.com/axioe/SKABLLMLearning.git C:\work\skab   # 경로는 짧게 (아래 문제 ② 참고)
cd C:\work\skab
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe tests\smoke_test.py
copy .env.example .env    # GEMINI_API_KEY 입력 (키는 저장소에 없음: 별도 보관본에서 복원)
.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

### 실측 결과

| 단계 | 소요 시간 | 결과 |
|---|---|---|
| git clone | 1s | 성공 (모델·데이터·지식 문서 모두 저장소에 포함) |
| 가상환경 생성 | 8s | 성공 |
| 패키지 설치 | 263s | 수정 후 성공 (아래 문제 ①②) |
| 스모크 테스트 | 32s | **7/7 통과** |
| **합계** | **약 5분** | 저장소만으로 복원 가능 확인 |

### 리허설에서 발견한 문제

| # | 증상 | 원인 | 조치 |
|---|---|---|---|
| ① | `pip install -r requirements.txt`가 `UnicodeDecodeError: 'cp949'`로 즉시 실패 | 한국어 Windows에서 pip가 한글 주석이 든 파일을 cp949로 읽음. Linux(Streamlit Cloud)는 UTF-8이라 지금까지 드러나지 않음 | `requirements.txt`, `requirements-local.txt` 첫 줄에 `# -*- coding: utf-8 -*-` 추가 (pip가 이 선언을 보고 UTF-8로 읽음) |
| ② | TensorFlow 설치 중 `OSError: No such file or directory ... health_check_service_server_builder_option.h` | Windows 경로 길이 제한(260자). 깊은 폴더에 clone하면 TensorFlow 헤더 경로가 넘침 | 짧은 경로에 clone (예: `C:\work\skab`). 또는 Windows 긴 경로 사용 설정 |

두 문제 모두 **배포 서버에서는 보이지 않고, 새 PC에서 처음 세울 때만 나타나는 문제**였습니다. 리허설을 하지 않았다면 발표 당일 다른 PC에서 처음 마주쳤을 문제입니다.

## 4. 롤백 리허설: 잘못된 배포 되돌리기

clone한 저장소에서 일부러 잘못된 커밋을 만들고, 검사가 잡아내는지와 되돌릴 수 있는지 확인했습니다 (원격 저장소에는 푸시하지 않음).

| 단계 | 내용 | 결과 |
|---|---|---|
| 1 | 정상 커밋에서 스모크 테스트 | 7/7 통과 |
| 2 | 잘못된 커밋: `CHUNK_SIZE` 500 → 300, `models/valve1_0.keras` 삭제 | — |
| 3 | 스모크 테스트 | **0/7 통과**: 누락 파일 경로와 `청크 30개 (기준 23)`을 정확히 보고, 종료 코드 1 |
| 4 | `git revert --no-edit HEAD` | 되돌림 커밋 생성, 정상 커밋과 파일 차이 없음 |
| 5 | 스모크 테스트 | **7/7 통과** (되돌림 + 재검증 21초) |

### 실제 배포에서 되돌리는 방법

```powershell
git log --oneline -5                 # 문제가 된 커밋 확인
git revert --no-edit <문제 커밋>      # 이력을 지우지 않고 되돌림 커밋을 새로 만듦
.venv\Scripts\python.exe tests\smoke_test.py
git push                             # CI 통과 확인 → Streamlit Cloud가 자동 재배포
```

- `git reset --hard` + 강제 푸시 대신 **`git revert`** 를 씁니다. 이력이 남고, 다른 사람이 받은 저장소와 충돌하지 않습니다.
- 재배포 후 Streamlit Cloud 화면이 이전 버전을 계속 보여주면, 앱 관리 메뉴에서 **Reboot app** 을 누릅니다.

## 5. 복원에 필요한 것과 보관 위치

| 항목 | 저장소에 있음 | 비고 |
|---|---|---|
| 소스 코드, 학습된 모델 25개, 시연 데이터 4개, 지식 문서 4개 | O | clone만으로 복원 |
| 패키지 버전 | O | `requirements.txt` (버전 고정) |
| FAISS 인덱스 | X | 실행 시 자동 생성 (`vector_index/`, 한글 경로면 임시 폴더) |
| `GEMINI_API_KEY` | **X** | `.env`(로컬)·Streamlit Secrets(배포)에만 둠. 키를 잃으면 Google AI Studio에서 재발급 |
| Ollama 모델 (`gemma4:e2b`) | X | `ollama pull gemma4:e2b` (로컬 시연용, 없어도 Gemini로 동작) |
