# 새끼늑대 (흰 털)

| 파일 | 트라이 수 | 텍스처 | 용도 |
|---|---|---|---|
| `wolf_pup.glb/.fbx` | 1,666 | 2048 | 기본 |
| `wolf_pup_outline.glb/.fbx` | 3,240 | 2048 | 검은 외곽선 포함 |

귀 끝까지 0.5m, 코에서 꼬리까지 0.64m. 뼈대 28개(이름은 `../wolf`와 같고 `Jaw`, `Tail4`가 없음), 동작 `Idle`(고개 갸웃, 꼬리 흔들기) / `Walk` / `Run` (30fps, 제자리). Unlit 재질로 쓰세요.

- 시트 없이 `../wolf`에 맞춰 새로 디자인했습니다. 형태와 얼굴 그림은 모두 `src/pup.py`에 있습니다(`build()`, `paint()`).
- 발이 미끄러지지 않는 이동 속도: 걷기 약 0.25m/s, 달리기 약 1.5m/s.

```sh
pip install -r ../brida/requirements.txt
python3 src/build.py          # 모델 생성 (../wolf/src 필요)
python3 tools/check_fbx.py    # FBX 확인
python3 tools/viewer.py       # viewer.html 갱신
```
