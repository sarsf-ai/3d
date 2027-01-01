# 3d

## BRIDA (브리다)

맥주 서버 유니폼 캐릭터. `brida/`에 바로 쓸 수 있는 에셋과 소스가 있습니다.

| 파일 | 트라이 수 | 텍스처 | 용도 |
|---|---|---|---|
| `brida.glb/.fbx` | 3,744 | 2048 | 기본 |
| `brida_outline.glb/.fbx` | 7,034 | 2048 | 검은 외곽선 포함 |
| `brida_ps1_810tris.glb/.fbx` | 810 | 128×128, 16비트 디더 | PS1 사양 |
| `beer_mug`, `pouch` | 230, 54 | 256 | 소품 |

- 키 163cm, 뼈대 26개, 동작 `Idle` / `Walk` / `Run` (30fps)
- 음영이 텍스처에 그려져 있으므로 Unlit 재질로 쓰세요. GLB는 이미 Unlit이고 FBX는 엔진에서 바꿔야 합니다.
- `viewer.html`을 브라우저로 열면 모델과 동작을 볼 수 있습니다.

### 폴더

- `src/` 모델, 텍스처, 리그, 동작을 만드는 Python 코드
- `ref/` 빌드에 필요한 원화 조각 (앞, 옆, 뒤, 소품, 머리)
- `textures/` 완성된 텍스처
- `tools/` 스크린샷, 비교, FBX 확인, 패키징 도구
- `work/` 중간 결과 (git 제외)

### 다시 빌드

Python 3.13 기준입니다. 빌드하면 `brida/`의 GLB, FBX, blend, 텍스처를 덮어씁니다.

```sh
cd brida
pip install -r requirements.txt
python3 src/build.py    # 모델 생성
python3 src/check.py    # 원화와 윤곽 비교
python3 tools/pack.py   # viewer.html 갱신, zip 생성
```

스크린샷은 Playwright가 설치된 환경에서 `cd tools && npm install && npm run shots`로 찍습니다.

## 브리다의 아버지

`father/`에 있습니다. 자세한 내용은 [father/README.md](father/README.md)를 보세요.

## 사막도적 잡몹

`bandit/`에 있습니다. 자세한 내용은 [bandit/README.md](bandit/README.md)를 보세요.

## 비대칭 사슴뼈 야수신

`deity/`에 있습니다. 자세한 내용은 [deity/README.md](deity/README.md)를 보세요.

## 숲의 늑대

`wolf/`에 있습니다. 자세한 내용은 [wolf/README.md](wolf/README.md)를 보세요.

## 새끼늑대

`wolf_pup/`에 있습니다. 자세한 내용은 [wolf_pup/README.md](wolf_pup/README.md)를 보세요.

## 노련한 총잡이

`gunslinger/`에 있습니다. 자세한 내용은 [gunslinger/README.md](gunslinger/README.md)를 보세요.

## 공허의 암살자

`assassin/`에 있습니다. 자세한 내용은 [assassin/README.md](assassin/README.md)를 보세요.
