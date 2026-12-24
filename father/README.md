# 브리다의 아버지 (맥주홀 주인)

| 파일 | 트라이 수 | 텍스처 | 용도 |
|---|---|---|---|
| `father.glb/.fbx` | 2,329 | 2048 | 기본 |
| `father_outline.glb/.fbx` | 4,522 | 2048 | 검은 외곽선 포함 |
| `father_120tris.glb/.fbx` | 134 | 32×32, 플랫, 디더링 없음 | 시트의 초저폴리 사양 |
| `tankard`, `keys` | 288, 292 | 256 | 소품 |

키 178cm, 뼈대 23개(브리다와 같은 이름), 동작 `Idle` / `Walk` / `Run` (30fps). Unlit 재질로 쓰세요.

```sh
pip install -r ../brida/requirements.txt
python3 src/build.py          # 모델 생성
python3 tools/check.py        # 원화와 윤곽 비교
python3 tools/check_fbx.py    # FBX 확인
python3 tools/viewer.py       # viewer.html 갱신
```
