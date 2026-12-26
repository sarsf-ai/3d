# 숲의 늑대 (흰 털)

| 파일 | 트라이 수 | 텍스처 | 용도 |
|---|---|---|---|
| `wolf.glb/.fbx` | 3,826 | 2048 | 기본 |
| `wolf_outline.glb/.fbx` | 7,408 | 2048 | 검은 외곽선 포함 |
| `wolf_no_necklace.glb/.fbx` | 6,084 | 2048 | 외곽선 포함, 목걸이 없음 |

귀 끝까지 1.22m, 코에서 꼬리 끝까지 2.0m(시트의 눈금자 기준). 뼈대 30개(네발, 턱, 귀, 꼬리 4마디), 동작 `Idle` / `Walk` / `Run` (30fps, 제자리). Unlit 재질로 쓰세요.

- 털은 시트의 회녹색을 흰색으로 바꿨습니다. 이끼, 고사리, 눈은 시트 색 그대로입니다. 색 변환은 `src/bake.py`의 `white()`에 있습니다.
- 목걸이는 별도 메시(`Necklace`)라 엔진에서 끌 수 있습니다.
- 초저폴리 버전과 부적 아이템은 만들지 않았습니다.
- 발이 미끄러지지 않는 이동 속도: 걷기 약 0.59m/s, 달리기 약 4.9m/s.

```sh
pip install -r ../brida/requirements.txt
python3 src/build.py          # 모델 생성
python3 tools/check.py        # 원화와 윤곽 비교
python3 tools/check_fbx.py    # FBX 확인
python3 tools/viewer.py       # viewer.html 갱신
```
