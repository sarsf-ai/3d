# 사막도적 잡몹

| 파일 | 트라이 수 | 텍스처 | 용도 |
|---|---|---|---|
| `bandit.glb/.fbx` | 3,340 | 2048 | 기본 |
| `bandit_outline.glb/.fbx` | 6,570 | 2048 | 검은 외곽선 포함 |
| `bandit_170tris.glb/.fbx` | 175 | 32×32, 플랫, 디더링 없음 | 시트의 초저폴리 사양 |
| `canteen`, `pouch` | 188, 76 | 256 | 소품 |

키 175cm, 뼈대 23개(브리다와 같은 이름), 동작 `Idle` / `Walk` / `Run` (30fps). Unlit 재질로 쓰세요.
얼굴 그림자는 텍스처에 구워져 있습니다. `src/bake.py`의 `shade()`에서 조절합니다.

```sh
pip install -r ../brida/requirements.txt
python3 src/build.py          # 모델 생성
python3 tools/check.py        # 원화와 윤곽 비교
python3 tools/check_fbx.py    # FBX 확인
python3 tools/viewer.py       # viewer.html 갱신
```
